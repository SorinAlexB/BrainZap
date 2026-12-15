# Exercises: 13.4 Performance, load testing and capacity

1. **Easy: a baseline.** Write a k6 test for the orders service with a realistic mix (70% reads, 25% list, 5% creates) and an open model. Find the throughput at which p99 crosses 300 ms.
2. **Medium: coordinated omission.** Run the same test with a closed model (constant VUs) and with an arrival-rate executor while injecting a 2 s pause into the service every 30 s. Compare reported p99 values and explain the difference.
3. **Medium: find and fix.** Under load, use the USE method, a trace and a CPU profile (flame graph) to find the top bottleneck. Fix it and measure the new saturation point.
4. **Hard: a capacity plan.** Write a one-page plan for a 5x traffic event: per-instance capacity, instance counts per zone, database and cache load at peak, autoscaling settings, third-party rate limits, and the load test you will run two weeks before.
