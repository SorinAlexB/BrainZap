# 10.6 Well-architected reviews and landing zones

> Track: **Deep** · Time: ~20 min · Prerequisites: [10.1 Cloud fundamentals](../01-cloud-fundamentals/README.md), [10.5 IaC security and policy as code](../05-iac-security-and-policy-as-code/README.md)
>
> You will be able to: run a well-architected review against the pillars your cloud provider defines, design a multi-account (or multi-subscription, multi-project) landing zone with identity, networking, logging and guardrails, and vend new accounts for teams safely and quickly.

## Why this matters

Most organisations start with one cloud account where production, staging and experiments live together, a few people have administrator access, and logs are wherever each service put them. It works until a staging script deletes production data, an auditor asks who can access customer data, or the bill cannot be split by team. A landing zone is the foundation that makes many teams safe in the cloud; a well-architected review is the habit that keeps each workload on it healthy.

## The essentials

### Well-architected frameworks

All three large providers publish one, with similar pillars:

| Pillar | Key questions |
| --- | --- |
| Operational excellence | Is everything in code? Can we observe, deploy and roll back safely? |
| Security | Least privilege, encryption, detection, incident response? |
| Reliability | Multi-zone, backups tested, quotas known, failure handled? |
| Performance efficiency | Right services and sizes, load tested? |
| Cost optimisation | Cost visible per team, waste removed, commitments used? |
| Sustainability (AWS) | Efficient use of resources, right regions and instance types? |

AWS has six pillars including sustainability; Azure's Well-Architected Framework has five (reliability, security, cost optimisation, operational excellence, performance efficiency); Google Cloud's Well-Architected Framework uses similar pillars. Each provides a free review tool (AWS Well-Architected Tool, Azure Well-Architected Review, Google's assessments) and lenses for specific workloads such as SaaS, serverless and machine learning.

**Running a review**: one workload at a time, with its team, in about two hours; answer the questions with evidence, record high and medium risks, choose the few improvements worth doing this quarter, and repeat yearly or after big changes. It complements the production readiness review ([15.1](../../15-capstone/01-production-readiness-review/README.md)).

### Landing zones

A landing zone is a pre-configured, multi-account environment with shared identity, networking, logging, security tooling and guardrails, into which teams deploy workloads.

```mermaid
flowchart TB
  Org["Organisation root<br/>(AWS Organizations, Azure management groups,<br/>Google Cloud organisation)"]:::infra
  Org -->|"guardrails: SCPs or policies"| Sec[Security OU]:::infra
  Org -->|"guardrails"| Infra[Infrastructure OU]:::infra
  Org -->|"strict guardrails"| Prod[Workloads: production OU]:::service
  Org -->|"looser guardrails"| NonProd[Workloads: non-production OU]:::service
  Org -->|"budget caps, auto-cleanup"| Sand[Sandbox OU]:::note
  Sec --> Log[(Log archive account:<br/>immutable audit logs)]:::data
  Sec --> Aud[Security tooling account:<br/>detection, posture]:::data
  Infra --> Net[Network hub: transit,<br/>egress, DNS, VPN]:::infra
  Prod --> PA[orders-prod account]:::service
  NonProd --> PS[orders-staging account]:::service
  IdP[Corporate IdP with SSO and MFA]:::client -->|"federated roles, no IAM users"| Org
  PA -->|"logs and findings"| Log
  PA -->|"private routing"| Net
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Accounts are the strongest isolation boundary; organisational units carry guardrails, central accounts hold logs, security tooling and shared networking, and people sign in once through the identity provider.*

The building blocks:

- **Accounts as boundaries.** Separate accounts (subscriptions, projects) per environment and often per workload or team. Blast radius, permissions, quotas and cost all follow the account.
- **Identity**: single sign-on from the corporate identity provider with MFA, permission sets or roles per job, no long-lived users or keys, break-glass accounts locked in a safe and alerted on.
- **Guardrails**: preventive (service control policies, Azure Policy, organisation policies: allowed regions, no public buckets, protect the logging setup) and detective (config rules, posture scanners) ([10.5](../05-iac-security-and-policy-as-code/README.md)).
- **Central logging**: audit logs (CloudTrail, Activity Log, Cloud Audit Logs) from every account into a locked log archive.
- **Networking**: a hub for shared connectivity (transit gateway or hub virtual network, centralised egress with inspection, private DNS, on-premises links), with spoke networks per workload and no overlapping address ranges.
- **Account vending**: a pipeline that creates a new account with baseline controls, budgets, networking and access in minutes, from a pull request or a portal ([14.2](../../14-specialisations/02-platform-engineering/README.md)).

Provider tools: AWS Control Tower with Account Factory (and Account Factory for Terraform), Azure landing zones (with Terraform or Bicep accelerators), and the Google Cloud setup checklist and foundation blueprints. Start from them rather than designing from scratch.

### Right-sized for a startup

A small SaaS does not need forty accounts. A sensible minimum: management (billing and organisation only), log archive, security, production, staging, and a sandbox per engineer or team with budget alerts. SSO from day one, a few guardrails (regions, root account protection, CloudTrail always on), and everything in code. Grow from there.

## In practice

Two service control policies every AWS organisation should consider (attach to workload OUs):

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "DenyOutsideApprovedRegions",
      "Effect": "Deny",
      "NotAction": ["iam:*", "organizations:*", "sts:*", "support:*", "budgets:*", "cloudfront:*", "route53:*"],
      "Resource": "*",
      "Condition": { "StringNotEquals": { "aws:RequestedRegion": ["eu-central-1", "eu-west-1"] } }
    },
    {
      "Sid": "ProtectAuditTrail",
      "Effect": "Deny",
      "Action": ["cloudtrail:StopLogging", "cloudtrail:DeleteTrail", "cloudtrail:UpdateTrail"],
      "Resource": "*"
    }
  ]
}
```

Test policies in a non-production OU first: a missing global service in `NotAction` breaks consoles and pipelines in surprising ways.

## Production checklist

- [ ] Production, non-production, logging and security live in separate accounts.
- [ ] People sign in through SSO with MFA; no long-lived access keys exist for humans.
- [ ] Preventive guardrails restrict regions and protect logging; detective controls report drift.
- [ ] Audit logs from every account flow into an immutable, central archive.
- [ ] New accounts are vended by a pipeline with baseline controls, budgets and networking.
- [ ] Each important workload has had a well-architected review in the last year, with tracked actions.

## Common mistakes

- **Everything in one account.** A staging mistake or a leaked key reaches production.
- **IAM users with keys for people.** Keys leak and never expire; use SSO and roles.
- **Landing zone by console clicks.** Nobody can reproduce or review it; keep it in code.
- **Overlapping IP ranges.** Networks that must later be connected cannot be.
- **Reviews as paperwork.** A list of 80 risks with no owners changes nothing; pick a few and fix them.

## Summary

- Well-architected frameworks give a shared checklist across operations, security, reliability, performance, cost and sustainability.
- Review workloads regularly with evidence, and act on a few high risks each time.
- A landing zone uses accounts as boundaries, SSO identity, guardrails, central logs, hub networking and automated account vending.
- Start from provider blueprints and right-size for your organisation.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- AWS, [Well-Architected Framework](https://docs.aws.amazon.com/wellarchitected/latest/framework/welcome.html) and [Organizing your AWS environment using multiple accounts](https://docs.aws.amazon.com/whitepapers/latest/organizing-your-aws-environment/organizing-your-aws-environment.html).
- Microsoft, [Azure Well-Architected Framework](https://learn.microsoft.com/en-us/azure/well-architected/) and [Azure landing zones](https://learn.microsoft.com/en-us/azure/cloud-adoption-framework/ready/landing-zone/).
- Google Cloud, [Well-Architected Framework](https://cloud.google.com/architecture/framework).
- Gregor Hohpe, [*Cloud Strategy*](https://leanpub.com/cloudstrategy) (Leanpub).

### Watch

- Gregor Hohpe's talks on cloud strategy and platforms, collected on his [GOTO speaker page](https://gotopia.tech/experts/255/gregor-hohpe).

### Reference

- [AWS Control Tower](https://docs.aws.amazon.com/controltower/), [Account Factory for Terraform](https://docs.aws.amazon.com/controltower/latest/userguide/aft-overview.html).
