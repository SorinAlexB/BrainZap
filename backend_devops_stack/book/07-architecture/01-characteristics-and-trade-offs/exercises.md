# Exercises: 7.1 Architecture characteristics and trade-offs

1. **Easy: pick the drivers.** For the orders SaaS, choose five driving characteristics and write one measurable scenario for each.
2. **Medium: trade-off afternoon.** Compare two designs for order history (one PostgreSQL with read replicas vs a separate read store fed by events) against your scenarios. List sensitivity points, trade-off points and risks, and write the decision as an ADR.
3. **Medium: fitness function.** Add an import rule test (import-linter, ArchUnit or dependency-cruiser) that keeps the domain free of framework imports, and a CI load test that fails if p99 latency exceeds your scenario.
4. **Hard: cost model.** Estimate the monthly cost of both designs from exercise 2 at current and 10x load, including on-call time. Does the cost change your decision?
