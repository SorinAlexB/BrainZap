# 10.1 Cloud fundamentals

> Track: **Core** · Time: ~20 min · Prerequisites: [1.1 How the web works](../../01-foundations/01-how-the-web-works/README.md), [6.5 Secrets and software supply chain security](../../06-security/05-secrets-and-identity/README.md)
>
> You will be able to: explain regions and availability zones, design a VPC with public and private subnets, apply least-privilege IAM, choose between compute options, and prefer managed services where they fit.

## Why this matters

The cloud makes it easy to start and easy to get badly wrong: a database in a public subnet, an access key with administrator rights in a laptop's dotfiles, a whole service in one availability zone that goes down with it, or a monthly bill that doubles because of data transfer nobody modelled. The concepts are similar across AWS, Google Cloud and Azure; learn them once, then map the names.

## The essentials

### Regions and availability zones

A **region** is a geographic area (for example Frankfurt). It contains several **availability zones** (AZs): separate data centres with independent power, cooling and networking, connected by low-latency links. AZ failures happen; region failures are rarer but real.

- Run production across **at least two AZs**, ideally three (instances, load balancer, database with a standby in another AZ).
- Multi-region is much harder (data replication, failover, cost); do it for a clear availability or latency requirement.
- Data residency rules (for example GDPR-driven policies) may constrain which regions you can use.

### Networking: VPCs and subnets

A **VPC** (virtual private cloud; a "VNet" in Azure) is your private network. Split it into subnets per AZ:

```mermaid
flowchart TB
  I[Internet]:::client -->|"HTTPS 443 only"| LB[Load balancer, public subnets]:::infra
  subgraph VPC["VPC across 2 to 3 availability zones"]
    LB -->|"app port, security group allows LB only"| APP[App instances, private subnets]:::service
    APP -->|"5432, security group allows app only"| DB[(Database, private subnets)]:::data
    APP -->|"outbound only"| NAT[NAT gateway, public subnet]:::infra
  end
  NAT -->|"package updates, APIs"| I
  I -.->|"no route in"| DB
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
```

*Only the load balancer and NAT gateway sit in public subnets; application and database live in private subnets that the internet cannot reach directly.*

- **Public subnets** hold only what must be reachable from the internet: load balancers, NAT gateways.
- **Private subnets** hold applications and databases; they reach the internet outbound through NAT (or not at all), and cloud services through private endpoints.
- **Security groups** (stateful, per resource) and network ACLs (stateless, per subnet) act as firewalls: allow only the ports and sources needed, for example "database accepts 5432 only from the app security group".

### Identity and access management (IAM)

IAM decides who (users, groups, roles, workloads) can do what (actions) on which resources.

- **No long-lived access keys** for humans: use single sign-on with short-lived sessions and MFA.
- **Workloads use roles**, not keys: instance roles, Kubernetes workload identity, CI OIDC federation (chapter 6.5).
- **Least privilege**: grant specific actions on specific resources; start narrow and widen with evidence. Use the provider's access analysis tools to find unused permissions.
- **Separate accounts or projects** for production, staging and development, so a mistake in one cannot touch another.
- Turn on audit logging (CloudTrail, Cloud Audit Logs, Azure Activity Log) for every account.

### Compute options

| Option | You manage | Good for |
| --- | --- | --- |
| Virtual machines (EC2, Compute Engine, Azure VMs) | OS, runtime, scaling | Full control, special workloads |
| Managed containers (ECS/Fargate, Cloud Run, Azure Container Apps) | The container image | Most stateless services, without operating a cluster |
| Kubernetes (EKS, GKE, AKS) | Workloads, and part of the cluster | Many services, need for its ecosystem and portability |
| Functions (Lambda, Cloud Functions, Azure Functions) | Code | Event-driven, spiky or low-volume workloads |

Choose the highest level of abstraction that meets your needs. A small team with a few services is often better served by a managed container platform than by Kubernetes.

### Prefer managed services

A managed database (RDS, Cloud SQL, Azure Database for PostgreSQL) gives you automated backups, point-in-time recovery, patching, Multi-AZ failover and monitoring. Operating that yourself is a full-time job. The same applies to queues, caches and object storage. You still own configuration, sizing, access control and testing your restores.

### The shared responsibility model

The provider secures the cloud (hardware, facilities, hypervisor, managed service internals); you secure what you put in it (configuration, IAM, data, network rules, your code). Most cloud breaches are customer misconfigurations.

### Know what costs money

Compute hours, storage, managed services, and **data transfer**: traffic out to the internet, across regions, and often across AZs, plus NAT gateway processing. Chapter 12.6 covers cost management; set a budget alert on day one.

### Well-architected frameworks

All three major providers publish a framework of best practices organised in pillars (operational excellence, security, reliability, performance efficiency, cost optimisation, and sustainability). They are good checklists for design reviews.

## Production checklist

- [ ] Production spans at least two AZs, including the database standby.
- [ ] Applications and databases are in private subnets; only load balancers are public.
- [ ] Security groups allow only required ports from required sources.
- [ ] Humans use SSO with MFA; workloads use roles; there are no long-lived keys.
- [ ] Production, staging and development are separate accounts or projects.
- [ ] Audit logging is on everywhere; root or owner accounts are locked down.
- [ ] Managed services are used for databases, queues and caches unless there is a reason not to.
- [ ] Budget alerts exist.

## Common mistakes

- **Single-AZ production.** An AZ incident becomes your outage.
- **Public databases.** Scanners find them within hours.
- **Administrator policies for applications.** One compromised service owns the account.
- **Everything in one account.** A staging script deletes production.
- **Ignoring data transfer.** Chatty cross-AZ or cross-region traffic and NAT costs surprise the bill.

## Summary

- Spread production across availability zones; go multi-region only with a clear reason.
- Private subnets for apps and data, public only for load balancers; tight security groups.
- IAM with SSO for humans, roles for workloads, least privilege, separate accounts per environment.
- Pick the highest-level compute that fits; prefer managed data services.
- You own your configuration under the shared responsibility model; watch data transfer costs.

For address planning, VPC endpoints, transit gateways, VPNs, hybrid DNS, troubleshooting and data-transfer costs, read the Deep chapter [10.7 Cloud networking in depth](../07-cloud-networking-in-depth/README.md).

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- AWS, [Well-Architected Framework](https://aws.amazon.com/architecture/well-architected/); Google Cloud, [Well-Architected Framework](https://cloud.google.com/architecture/framework); Microsoft, [Azure Well-Architected Framework](https://learn.microsoft.com/en-us/azure/well-architected/).
- AWS, [Amazon Builders' Library](https://aws.amazon.com/builders-library/): how Amazon builds and operates services, written by its senior engineers.
- Forrest Brazeal, [The Cloud Resume Challenge](https://cloudresumechallenge.dev/): a well-known hands-on project that touches most cloud fundamentals.

### Watch

- freeCodeCamp, [YouTube channel](https://www.youtube.com/@freecodecamp): long, free cloud courses (for example AWS, Azure and Google Cloud certification preparation).

### Reference

- AWS, [Shared Responsibility Model](https://aws.amazon.com/compliance/shared-responsibility-model/).
- AWS, [IAM security best practices](https://docs.aws.amazon.com/IAM/latest/UserGuide/best-practices.html).
- Google Cloud, [Regions and zones](https://cloud.google.com/compute/docs/regions-zones).
