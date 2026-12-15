# Exercises: 6.8 DAST, API security testing and fuzzing

1. **Easy: baseline scan.** Run a ZAP baseline scan against the orders app in Docker Compose and fix every header and cookie finding.
2. **Medium: authenticated API testing.** Run Schemathesis with a real token against your OpenAPI spec and fix every 500 and schema mismatch it finds.
3. **Medium: BOLA suite.** Generate cross-user tests for every endpoint with an id parameter from the OpenAPI spec, and run them in CI.
4. **Hard: fuzz a parser.** Write a fuzz target for one parser in your code (money, dates, CSV import or a webhook payload) with Go fuzzing, Atheris or Jazzer, run it for an hour, and fix what it finds.
