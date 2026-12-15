# Exercises: 7.8 Resilience: timeouts, retries, circuit breakers, load shedding

1. **Easy: timeouts audit.** List every outbound call of the orders service (database, cache, payments, email). Write down its current timeouts and replace any missing or default ones with values based on measured latency.
2. **Medium: retry storm.** Put a fault-injecting proxy (Toxiproxy, or Envoy fault injection) between orders and a stub payments service. Make payments return 503 for 30 s while load-testing. Compare request volume at payments with naive retries, with backoff and jitter, and with a retry budget.
3. **Medium: circuit breaker with fallback.** Add a circuit breaker around the recommendations call on the order page, with a fallback of "no recommendations". Inject 5 s latency into recommendations and show order page p99 stays under 300 ms.
4. **Hard: load shedding.** Add a concurrency limit to the orders API that rejects with 503 when more than N requests are in flight, and drop requests whose client deadline (from a header) has passed. Load-test at twice capacity with and without it and compare goodput (successful responses per second within the client's timeout).
