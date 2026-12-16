# Exercises: 14.8 Observability engineering: collectors and cardinality

1. **Easy: cardinality audit.** List the ten metrics with the most series in a Prometheus instance and find the label responsible for each.
2. **Medium: pipeline.** Deploy collectors as agent and gateway in kind for the orders services, with k8s attributes, batching and memory limits.
3. **Medium: tail sampling.** Configure tail sampling that keeps errors, traces slower than 500 ms and 5 percent of the rest; verify with generated traffic.
4. **Hard: resilience and cost.** Take the trace backend offline for five minutes and show the persistent queue recovering, then build a per-team dashboard of telemetry volume.
