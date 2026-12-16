# 12.6 Cloud cost and FinOps

> Track: **Deep** · Time: ~20 min · Prerequisites: [10.1 Cloud fundamentals](../../10-cloud-and-infrastructure/01-cloud-fundamentals/README.md)
>
> You will be able to: attribute cloud spend to teams and services, find the usual sources of waste, choose between on-demand, committed and spot capacity, and make cost a metric engineers see next to latency and errors.

## Why this matters

In the cloud, every engineer can spend money with a line of configuration: a forgotten load-test cluster, debug logging left on, a NAT gateway carrying terabytes, an oversized database "to be safe". Bills grow faster than traffic, and nobody knows which service is responsible. FinOps is the practice of making cost visible and owned, so engineering teams can make trade-offs between cost, speed and reliability deliberately.

## The essentials

### Make cost visible and owned

- **Tag or label every resource** with owner team, service and environment; enforce it with policy (IaC checks or cloud organisation policies).
- **Allocate** shared costs (Kubernetes clusters, networking) to teams by usage: tools such as OpenCost apportion cluster cost by namespace and label.
- **Show cost per service and per unit of business**: cost per 1,000 requests, per order, per active customer. Unit costs reveal efficiency trends that the total bill hides.
- **Budgets and anomaly alerts** per account and team.

### The usual waste

| Source | Fix |
| --- | --- |
| Idle and forgotten resources (test clusters, unattached disks, old snapshots, idle load balancers) | Tag-based cleanup, TTLs on non-production resources, scheduled shutdown outside working hours |
| Overprovisioned instances and requests | Right-size from utilisation data; Kubernetes requests from measured usage (VPA recommendations) |
| Data transfer (cross-AZ, cross-region, internet egress, NAT gateways) | Keep chatty traffic within a zone where safe, use private endpoints for cloud services instead of NAT, compress, cache at the CDN |
| Logs and metrics volume | Sample debug logs, drop noisy ones at the collector, control metric cardinality, tier retention |
| Storage that never ages out | Lifecycle rules to cheaper storage classes and expiry |

### Pricing models

- **On-demand**: flexible, most expensive per hour.
- **Commitments** (Savings Plans and Reserved Instances on AWS, committed use discounts on Google Cloud, reservations and savings plans on Azure): large discounts for committing to a baseline of usage for one or three years. Cover the steady baseline, not peaks.
- **Spot / preemptible** capacity: deep discounts for capacity the provider can reclaim at short notice. Good for stateless, fault-tolerant work (batch jobs, CI runners, some stateless service replicas with enough on-demand capacity underneath).
- **Architecture choices** matter more than discounts: serverless for spiky, low-volume workloads; ARM-based instances often give better price-performance where your software supports them.

### FinOps as a practice

```mermaid
flowchart LR
  I["Inform<br/>tags, allocation,<br/>dashboards per team"]:::service -->|"visible and owned costs"| O["Optimise<br/>rightsizing, commitments,<br/>remove waste"]:::service
  O -->|"savings and targets"| Op["Operate<br/>budgets, alerts,<br/>unit cost per customer"]:::service
  Op -->|"new usage and anomalies"| I
  Op -.->|"anomaly alert"| Inv[Investigate spike within a day]:::risk
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*FinOps is a loop: make spend visible and owned, optimise it, then run it with budgets and unit costs that feed the next round.*

The FinOps Foundation describes an iterative cycle of **inform** (visibility and allocation), **optimise** (rates and usage) and **operate** (continuous governance). The key cultural point: engineers own the cost of what they build, with data in front of them, rather than a finance team chasing them once a quarter.

### Cost is a design input

Estimate the cost of a design before building it: instance hours, storage growth, data transfer paths, managed-service pricing, and observability volume. Include cost in architecture reviews and in the production readiness review (chapter 15.1).

## Production checklist

- [ ] Every resource is tagged with owner, service and environment; untagged resources are flagged.
- [ ] Cost per service and a unit cost (per request or per order) are on a dashboard the team sees.
- [ ] Budgets and anomaly alerts exist per account and team.
- [ ] Non-production environments shut down or scale to zero outside working hours.
- [ ] Instances and Kubernetes requests are right-sized from utilisation data at least quarterly.
- [ ] Commitments cover the steady baseline; spot is used for fault-tolerant workloads.
- [ ] Storage, log and metric retention have lifecycle rules.

## Common mistakes

- **No ownership tags.** Nobody can tell which team or service drives a cost spike.
- **Committing to peak usage.** You pay for unused commitments.
- **Ignoring data transfer.** It is invisible in architecture diagrams and large on the bill.
- **Observability without limits.** Logs and high-cardinality metrics can cost more than the service.
- **Optimising cost at the expense of reliability without deciding to.** For example, single-AZ databases to save money.

## Summary

- Tag everything, allocate shared costs, and show cost per service and per unit of business.
- Most waste is idle resources, overprovisioning, data transfer and telemetry volume.
- Commitments for the steady baseline, spot for fault-tolerant work, architecture choices first.
- FinOps cycles through inform, optimise, operate, with engineers owning their costs.
- Treat cost as a design input alongside latency and reliability.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- J.R. Storment and Mike Fuller, *Cloud FinOps*, 2nd ed. (O'Reilly, 2023). The standard book on the practice.
- [FinOps Foundation: FinOps Framework](https://www.finops.org/framework/).
- AWS Well-Architected, [Cost Optimization Pillar](https://docs.aws.amazon.com/wellarchitected/latest/cost-optimization-pillar/welcome.html).

### Watch

- [FinOps Foundation YouTube channel](https://www.youtube.com/@FinOpsFoundation): talks and practitioner case studies.

### Reference

- [OpenCost](https://www.opencost.io/) for Kubernetes cost allocation.
- Your provider's cost tools: AWS Cost Explorer and Budgets, Google Cloud Billing reports and budgets, Azure Cost Management.
