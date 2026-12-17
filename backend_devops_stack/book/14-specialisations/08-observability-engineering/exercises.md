# Exercises: 14.8 Observability engineering: collectors and cardinality

1. **Easy: cardinality audit.** List the ten metrics with the most series in a Prometheus instance and find the label responsible for each.
2. **Medium: pipeline.** Deploy collectors as agent and gateway in kind for the orders services, with k8s attributes, batching and memory limits.
3. **Medium: tail sampling.** Configure tail sampling that keeps errors, traces slower than 500 ms and 5 percent of the rest; verify with generated traffic.
4. **Hard: resilience and cost.** Take the trace backend offline for five minutes and show the persistent queue recovering, then build a per-team dashboard of telemetry volume.
5. **Medium: follow one request.** Add `traceparent` propagation through the orders queue, write `trace_id` and `span_id` into every log line, and enable exemplars on the request latency histogram. Starting from a latency alert, reach the slow request's trace, its logs and (if you run a profiler) its profile without matching timestamps by hand.
6. **Hard: a cardinality budget.** Compute the series count of your five largest metrics from their label values and check it against the store. Cut the total by half with a collector `transform` or `filter` processor and recording rules, without breaking any dashboard or alert, and publish a per-team series dashboard with a budget line.
