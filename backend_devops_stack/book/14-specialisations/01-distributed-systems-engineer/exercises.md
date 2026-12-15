# Exercises: 14.1 Distributed systems engineer: build and test a replicated store

1. **Easy: guarantees.** For three features of the orders SaaS (order ids, inventory counts, activity feed) choose the consistency model each needs and justify it.
2. **Medium: Gossip Glomers.** Solve the echo, unique id and broadcast challenges with Maelstrom, including the partition nemesis.
3. **Medium: read the history.** Run a Maelstrom linearizable key-value workload against a deliberately buggy node and explain the anomaly the checker reports.
4. **Hard: a replicated store.** Implement a small Raft-backed key-value store (or use hashicorp/raft or etcd/raft), and test leader failover, partitions and restarts with Jepsen or Maelstrom.
