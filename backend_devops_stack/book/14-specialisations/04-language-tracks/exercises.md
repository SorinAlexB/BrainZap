# Exercises: 14.4 Language tracks: Java and Spring, Go, Node.js, Python

1. **Easy: map the stack.** For your chosen language, fill a table of the cookbook's concerns (config, HTTP, validation, data, migrations, jobs, telemetry, tests, packaging) with the libraries you would use and why.
2. **Medium: runtime in a container.** Run the service with a 512 MiB memory limit and one CPU, load test it, and tune the runtime settings (heap percentage, GOMAXPROCS, worker count) until it is stable.
3. **Medium: concurrency hazard.** Reproduce one classic pitfall of your language (blocked event loop, goroutine leak, blocking call in async Python, self-invoked @Transactional) and fix it with a test.
4. **Hard: port a service.** Port the orders API readiness, one endpoint and one background job to a second language, keeping the same OpenAPI contract and contract tests.
