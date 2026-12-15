# Exercises: 14.3 High-performance backend: profiling and efficient I/O

1. **Easy: USE checklist.** Fill a USE table (CPU, memory, disk, network, DB pool) for the orders API under a load test and name the first saturated resource.
2. **Medium: flame graph.** Capture a CPU profile of the orders API under load, find the widest frame, optimise it, and show before and after with benchmarks.
3. **Medium: round trips.** Find an N+1 query or per-item cache call and replace it with a batch; compare p99 latency.
4. **Hard: continuous profiling.** Deploy Pyroscope or Parca next to the service in a test cluster and use it to explain a latency regression you introduce on purpose.
