# Exercises: 4.1 Data modelling and SQL

1. **Easy: model it.** Write the DDL for the orders schema in this chapter with every constraint, and try to insert rows that violate each one.
2. **Medium: queries.** Write SQL for: top ten products by revenue last 30 days; customers with no orders; each customer's latest order (window function); daily order counts with a 7-day moving average.
3. **Medium: index from the plan.** Load one million orders with generated data. Run `EXPLAIN ANALYZE` on the "customer's latest orders" query, add the composite index, and compare plans and timings.
4. **Hard: pagination.** Implement `GET /orders?limit=50&after=<cursor>` with keyset pagination over `(created_at, id)`. Show that page 2,000 is as fast as page 1, and that rows inserted during paging are neither skipped nor duplicated.
