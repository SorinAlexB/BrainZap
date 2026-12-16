# Exercises: 8.2 Scaling reads and writes

1. **Easy: pick the rung.** For three paths in the orders SaaS (product page, order history, checkout), state the read/write ratio and the next scaling step you would take.
2. **Medium: read model.** Build an `order_history` read model updated from `OrderPlaced` and `OrderShipped` events with idempotent upserts, and a script that rebuilds it from scratch.
3. **Medium: batch writes.** Implement the batched view counter, load-test it, and compare database writes per second before and after.
4. **Hard: hot tenant.** Simulate one tenant producing 50% of traffic. Measure the effect on others, then apply two remedies (local cache, dedicated partition or rate limit) and measure again.
