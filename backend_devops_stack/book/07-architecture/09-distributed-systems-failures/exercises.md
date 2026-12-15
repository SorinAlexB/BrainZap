# Exercises: 7.9 Distributed systems: failures, clocks and consensus

1. **Easy: classify.** For five remote calls in the orders SaaS, state what happens on timeout today and whether a retry is safe. Fix the unsafe ones with idempotency keys.
2. **Medium: fenced leader.** Implement the database lease with fencing for the nightly billing job, then simulate a pause (sleep past expiry) and show the stale write being rejected.
3. **Medium: etcd quorum.** Run a 3-node etcd cluster in Compose, kill one node and then two, and record what reads and writes do in each state.
4. **Hard: partition test.** Use Toxiproxy or tc to partition and delay links between your service and its database replica. Document every anomaly users would see and the fix for each.
