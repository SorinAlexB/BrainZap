# Exercises: 2.5 Testing strategy for backend services

1. **Easy: inventory.** List the tests the orders service needs, grouped as unit, integration, contract and end-to-end. For each group, estimate how many and how long they take.
2. **Medium: real database.** Replace any database mocks with Testcontainers PostgreSQL. Isolate tests with a rolled-back transaction per test, run them in parallel, and record the suite time.
3. **Medium: failure paths.** Stub the payment provider with WireMock (or an equivalent) and write tests for a timeout, a 503, and a duplicate webhook. Assert on what the API returns and what is stored.
4. **Hard: a contract.** Split pricing into a separate service. Write a Pact consumer test in the orders service and a provider verification in pricing, and make the provider's CI fail when it breaks the contract.
