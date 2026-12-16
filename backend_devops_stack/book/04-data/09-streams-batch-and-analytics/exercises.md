# Exercises: 4.9 Streams, batch and analytics storage

1. **Easy: partitions.** Create a 6-partition topic, produce order events keyed by order id, run three consumers in one group, and show the ordering you get per order and across orders.
2. **Medium: idempotent consumer.** Build the region-totals consumer, kill it mid-stream several times, and prove the totals are exact.
3. **Medium: late events.** With Kafka Streams, Flink or a small script, count orders per minute by event time, send some events five minutes late, and handle them explicitly.
4. **Hard: analytics without the primary.** Land order data in Parquet (via CDC or a nightly export), query revenue by region with DuckDB, and compare query time with the same query on PostgreSQL.
