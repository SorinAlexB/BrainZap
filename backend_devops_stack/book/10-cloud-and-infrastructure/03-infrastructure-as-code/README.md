# 10.3 Infrastructure as code with Terraform and OpenTofu

> Track: **Core** · Time: ~15 min · Prerequisites: [10.1 Cloud fundamentals](../01-cloud-fundamentals/README.md), [9.3 Continuous integration](../../09-delivery/03-continuous-integration-with-github-actions/README.md)
>
> You will be able to: define infrastructure declaratively with Terraform or OpenTofu, manage state safely, structure code with modules and per-environment configuration, review plans in CI, and detect drift.

## Why this matters

Infrastructure created by clicking in a console cannot be reviewed, reproduced, or recovered. Nobody remembers which settings the production database has, staging quietly differs from production, and rebuilding after a disaster takes days. Infrastructure as code (IaC) makes infrastructure changes go through the same pull request, review and pipeline as application code, and turns "rebuild the environment" into running a command.

## The essentials

### Declarative tools

You describe the desired end state; the tool computes and applies the difference.

| Tool | Language | Notes |
| --- | --- | --- |
| Terraform | HCL | The most widely used multi-cloud tool; licensed under the Business Source License since August 2023 |
| OpenTofu | HCL | Open-source (MPL 2.0) fork of Terraform under the Linux Foundation, created in 2023; largely compatible |
| Pulumi | TypeScript, Python, Go, C#, Java | Real programming languages, same plan/apply model |
| AWS CloudFormation / CDK, Azure Bicep, Google Cloud Infrastructure Manager | Provider-specific | Tight integration, one cloud only |
| Crossplane | Kubernetes resources | Manage cloud resources from Kubernetes |

Configuration management tools (Ansible, Chef, Puppet) configure the inside of machines; with containers and managed services you need them much less.

### The core workflow

```mermaid
flowchart LR
  Dev[Engineer edits .tf files]:::client -->|"pull request"| CI["CI: fmt, validate,<br/>scan, plan"]:::service
  CI -->|"plan posted as PR comment"| RV{"Reviewer reads plan:<br/>any destroy or replace?"}:::service
  RV -->|"approved, merged"| AP["CI applies the saved plan<br/>with an OIDC role"]:::infra
  AP -->|"API calls"| Cloud[(Cloud resources)]:::data
  AP <-->|"lock, read, write"| ST[("Remote state<br/>encrypted, versioned")]:::data
  RV -.->|"unexpected replace of a database"| Stop[Stop and fix the code]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Every change goes through a reviewed plan, and only CI applies the exact plan that was reviewed, with the state locked while it runs.*

```bash
tofu init      # download providers, configure the state backend
tofu plan      # show what would change: create, update in place, destroy, replace
tofu apply     # make the changes (in CI, apply the exact saved plan)
```

(Replace `tofu` with `terraform` for Terraform.) **Read every plan.** A one-word change can show "must be replaced" on a database: destroy and recreate, with your data.

### State

The tool keeps a **state file** mapping your code to real resource IDs. It is critical and sensitive:

- Store it in a **remote backend** with locking (an object storage bucket with locking, or a managed service), never on a laptop or in git.
- It contains secrets in plain text (generated passwords, connection strings): encrypt it at rest and restrict access.
- Split state by environment and by component (network, data, apps), so a plan touches a small, understandable set of resources and blast radius is limited.

### Modules and environments

Put reusable building blocks in **modules** (a "service with load balancer and database" module). Instantiate them per environment with different variables. Keep environments in separate directories (or separate state) rather than relying on one configuration with many conditionals; the most common layout is `envs/staging` and `envs/prod` calling shared modules, with production pinned to a tested module version.

```hcl
module "orders_db" {
  source            = "../../modules/postgres"
  name              = "orders"
  instance_class    = "db.t4g.medium"
  multi_az          = true
  deletion_protection = true
  backup_retention_days = 14
}
```

### IaC in CI (GitOps for infrastructure)

- On a pull request: format check, validate, lint (tflint), security scan (Checkov, Trivy config scanning), and `plan` posted as a comment for review.
- On merge: `apply` the reviewed plan, using OIDC credentials, never a person's keys.
- Tools such as Atlantis automate this flow.

### Drift

Drift is when real infrastructure differs from the code, usually because someone changed it by hand. Run a scheduled `plan` and alert when it is not empty. Restrict console write access in production so that IaC stays the only way changes happen (with a documented break-glass procedure for emergencies).

### Protect what matters

Enable deletion protection on databases and buckets, use lifecycle rules such as `prevent_destroy`, and make plans that destroy stateful resources require explicit extra approval.

## Production checklist

- [ ] All production infrastructure is defined in code, in version control.
- [ ] Remote state with locking and encryption; access restricted.
- [ ] State is split per environment and component.
- [ ] Every change goes through a pull request with an automated plan, lint and security scan.
- [ ] Applies run from CI with federated credentials.
- [ ] Scheduled drift detection alerts on differences.
- [ ] Stateful resources have deletion protection and need extra approval to destroy.
- [ ] Modules are versioned; production uses pinned versions.

## Common mistakes

- **Local state files.** Lost laptops and conflicting applies corrupt infrastructure.
- **Not reading the plan.** "Forces replacement" on a database means data loss.
- **One giant state for everything.** Slow plans, huge blast radius, people afraid to apply.
- **Clicking in the console to fix things.** The next apply reverts it, or worse, the code no longer describes reality.
- **Secrets in variables files in git.** Use a secrets manager reference.

## Summary

- Infrastructure as code makes infrastructure reviewable, reproducible and recoverable.
- Declarative tools plan the difference between code and reality; always read the plan.
- Remote, locked, encrypted state, split by environment and component.
- Modules for reuse, separate configurations per environment, pinned versions for production.
- Plans in pull requests, applies from CI, drift detection, deletion protection.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Yevgeniy Brikman, *Terraform: Up & Running*, 3rd ed. (O'Reilly, 2022). The practical book on Terraform (and by extension OpenTofu).
- Kief Morris, *Infrastructure as Code*, 3rd ed. (O'Reilly, 2025). Principles and patterns independent of any tool.

### Watch

- HashiCorp, [Terraform tutorials](https://developer.hashicorp.com/terraform/tutorials): official step-by-step tutorials with short videos for each cloud.

### Reference

- [OpenTofu documentation](https://opentofu.org/docs/) and [Terraform documentation](https://developer.hashicorp.com/terraform/docs).
- [Pulumi documentation](https://www.pulumi.com/docs/).
- [Checkov](https://www.checkov.io/) and [tflint](https://github.com/terraform-linters/tflint) for static analysis of IaC.
- [Atlantis](https://www.runatlantis.io/): pull-request automation for Terraform and OpenTofu.
