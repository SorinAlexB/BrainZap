# Exercises: 1.7 Choosing a backend language

1. **Easy: your shortlist.** For the orders service, score three candidate languages on team skills, libraries (PostgreSQL driver, HTTP framework, cloud SDK), workload fit and operations. Write the result as a one-page ADR.
2. **Easy: complexity hunt.** Find a function in a codebase you know that has a loop inside a loop or a query inside a loop. Write its Big-O cost and a faster version.
3. **Medium: prototype and measure.** Implement `GET /orders/{id}` (one PostgreSQL query) in two languages. Containerise both and compare image size, idle memory and p99 latency at 200 requests per second.
4. **Hard: break the runtime.** In your chosen language, add an endpoint that does 200 ms of CPU work. Load the service and observe what happens to the latency of other endpoints. Fix it in the way that suits the runtime (worker threads, a process pool, or a background job) and measure again.
