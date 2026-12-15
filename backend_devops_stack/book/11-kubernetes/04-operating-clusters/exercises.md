# Exercises: 11.4 Operating clusters: upgrades, autoscaling, tenancy

1. **Easy: upgrade plan.** For a cluster two minor versions behind, write the upgrade plan: release notes to read, deprecated API scan, add-on versions, node pool strategy and rollback point.
2. **Easy: PDBs.** Add a PodDisruptionBudget to each orders service in a kind cluster, then drain a node and watch evictions wait.
3. **Medium: right-size.** Run VPA in recommendation mode for a week of load tests, then update requests and compare node count before and after.
4. **Medium: scale a worker.** Scale the orders email worker with KEDA on queue length, including to zero, and measure the time to first job processed after idle.
5. **Hard: tenancy.** Onboard two teams onto a shared cluster with quotas, limit ranges, SSO-mapped RBAC, default-deny network policies and an admission policy, then prove one team cannot read or reach the other.
