# Exercises: 4.3 ORMs and data-access patterns

1. **Easy: see the SQL.** Turn on SQL logging for the orders service's ORM and load the order list page. Count the queries.
2. **Medium: kill the N+1.** Fix the list with eager loading, then add a test that fails if the endpoint runs more than three queries.
3. **Medium: repository and unit of work.** Put order loading and saving behind a repository interface, with an in-memory version for tests and an ORM version for production. Make the use-case tests run without a database.
4. **Hard: zero-downtime migration.** Rename `orders.total` to `total_cents` using expand and contract across four deploys. Run old and new code against the database between each step to prove nothing breaks.
