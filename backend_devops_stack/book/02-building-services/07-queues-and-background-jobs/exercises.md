# Exercises: 2.7 Queues, background jobs and event logs

1. **Easy: what goes async.** For the orders service, list every action on "place order" and mark which must happen in the request and which can move to background jobs. What does the API return?
2. **Medium: a Postgres job queue.** Implement a jobs table and a worker using `FOR UPDATE SKIP LOCKED`, with exponential backoff (`run_at = now() + base * 2^attempts + jitter`) and a dead state after 5 attempts. Run 4 workers and prove no job runs twice concurrently.
3. **Medium: idempotent consumer.** Make the "send confirmation email" job idempotent with a `processed_messages` table written in the same transaction as the email outbox record. Kill the worker at random points and show each email is recorded exactly once.
4. **Hard: Kafka ordering and lag.** Run Kafka or Redpanda locally. Produce order events keyed by order ID to a topic with 6 partitions and consume with 3 consumers in a group. Show per-order ordering holds, then stop one consumer and watch rebalancing and lag.
