# Exercises: 9.2 Docker Compose and local environments

1. **Easy: one command.** Make `docker compose up` start the orders API, worker, PostgreSQL and Redis with health checks and a migration job. Time a fresh clone to working API.
2. **Medium: seed and reset.** Add seed data and a `make reset-db` target. Add a `tools` profile with Mailpit and confirm order emails arrive there.
3. **Medium: live reload.** Configure Compose Watch so code changes reach the container in under two seconds and dependency changes trigger a rebuild.
4. **Hard: real integration tests.** Replace any in-memory database in tests with Testcontainers, run them in CI, and compare run time and bugs found.
