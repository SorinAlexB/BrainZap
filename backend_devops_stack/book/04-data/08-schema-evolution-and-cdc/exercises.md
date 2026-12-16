# Exercises: 4.8 Schema evolution and change data capture

1. **Easy: safe rename.** Rename `orders.total` to `orders.amount` with expand and contract, deploying between steps, while a load test runs with zero errors.
2. **Medium: event compatibility.** Put the `OrderPlaced` schema in a registry (or a JSON Schema check in CI) and show the build failing on a breaking change.
3. **Medium: CDC pipeline.** Run PostgreSQL, Kafka and Debezium locally with Compose. Capture the outbox and feed a consumer that maintains a read model.
4. **Hard: slot incident.** Stop the connector, generate writes, and watch WAL grow. Add `max_slot_wal_keep_size`, a slot-lag alert and a runbook for recovery, including re-snapshotting.
