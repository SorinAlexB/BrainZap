# Exercises: 12.6 Cloud cost and FinOps

1. **Easy: tagging policy.** Write a tagging policy (required tags, allowed values) and an IaC check (Checkov custom policy, OPA, or a tflint rule) that fails when a resource lacks the required tags.
2. **Medium: estimate a design.** Estimate the monthly cost of the orders service in one cloud using the provider's pricing calculator: three-zone compute, managed PostgreSQL with standby, Redis, load balancer, NAT, 2 TB of monthly egress, and logs at 50 GB per day. Which three items dominate, and how would you reduce each?
3. **Hard: Kubernetes cost allocation.** Install OpenCost in your kind cluster (or a real one), label workloads by team, and produce cost per namespace. Find the most overprovisioned workload by comparing requests with actual usage.
