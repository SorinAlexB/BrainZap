# Exercises: 14.1 Distributed systems engineer: build and test a replicated store

1. **Easy: guarantees.** For three features of the orders SaaS (order ids, inventory counts, activity feed) choose the consistency model each needs and justify it.
2. **Medium: Gossip Glomers.** Solve the echo, unique id and broadcast challenges with Maelstrom, including the partition nemesis.
3. **Medium: read the history.** Run a Maelstrom linearizable key-value workload against a deliberately buggy node and explain the anomaly the checker reports.
4. **Hard: a replicated store.** Implement a small Raft-backed key-value store (or use hashicorp/raft or etcd/raft), and test leader failover, partitions and restarts with Jepsen or Maelstrom.
5. **Hard: crash-test your WAL.** Implement the WAL from the chapter with group commit, then write a harness that kills the process with SIGKILL at random moments while a client writes and records acknowledgements. After 1,000 restarts, prove that every acknowledged write is present and that no record fails its checksum.
6. **Hard: a deterministic simulator.** Drive a three-node leader election with the simulator sketch, add the invariant "at most one leader per term", and find (or prove absent with 10,000 seeds) a bug in your election code.
