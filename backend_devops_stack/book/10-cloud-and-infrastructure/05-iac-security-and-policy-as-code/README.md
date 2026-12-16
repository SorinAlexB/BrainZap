# 10.5 IaC security and policy as code

> Track: **Core** · Time: ~20 min · Prerequisites: [10.3 Infrastructure as code with Terraform and OpenTofu](../03-infrastructure-as-code/README.md), [9.6 Pipeline security and hardening](../../09-delivery/06-pipeline-security/README.md)
>
> You will be able to: scan Terraform and Kubernetes code for misconfigurations before they are applied, write your own rules as policy as code with OPA/Rego or Kyverno, enforce them in CI, at admission time and with cloud guardrails, protect state, and detect drift.

## Why this matters

Most cloud breaches are not clever exploits; they are a public bucket, a security group open to the world, an unencrypted database or an over-broad IAM role. When infrastructure is code, those mistakes are visible in a pull request, which means a machine can catch them before they exist. Policy as code turns "our rules" from a wiki page into tests that run on every change and at every layer.

## The essentials

### Guardrails at four layers

```mermaid
flowchart LR
  Dev["Engineer edits<br/>Terraform or manifests"]:::client -->|"pre-commit:<br/>fmt, validate, scan"| PR[Pull request]:::service
  PR -->|"CI: plan, scanners,<br/>custom policies on plan JSON"| Gate{"Policy result"}:::service
  Gate -->|"deny"| Fix[Fail with a clear message]:::risk
  Gate -->|"pass + review"| Apply["Apply from CI<br/>with OIDC role"]:::infra
  Apply -->|"API calls"| Cloud[(Cloud account)]:::data
  Org["Org guardrails:<br/>SCPs, Azure Policy,<br/>GCP Org Policy"]:::infra -.->|"blocks forbidden actions<br/>even outside IaC"| Cloud
  Adm["Kubernetes admission:<br/>Kyverno, Gatekeeper, VAP"]:::infra -.->|"rejects bad objects"| K8s[(Cluster)]:::data
  Apply -->|"manifests"| K8s
  Cloud -->|"config scan and drift"| Det[CSPM and drift detection]:::note
  Det -.->|"alert, open PR"| PR
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*CI checks catch mistakes early, organisation guardrails and admission control stop what slips past or bypasses IaC, and detection finds what already exists.*

1. **Before merge**: scanners and custom policies on the code and on the plan.
2. **At the organisation level**: preventive controls in the cloud (AWS Service Control Policies, Azure Policy, Google Cloud Organization Policy) that no single account or pipeline can override, for example "no public S3 buckets", "only these regions".
3. **At admission**: Kubernetes admission controllers reject non-compliant objects regardless of who applies them.
4. **After the fact**: cloud security posture management (CSPM) and drift detection catch console changes and old resources.

### Scanners for known misconfigurations

Checkov, Trivy (which absorbed tfsec), KICS and Terrascan ship hundreds of rules (encryption, public exposure, logging, IAM wildcards) for Terraform, CloudFormation, Kubernetes, Helm and Dockerfiles. Run one in pre-commit and in CI, output SARIF so findings appear in the pull request, and record accepted exceptions in code with a reason and an expiry.

### Custom policies: OPA and Rego, Kyverno, Sentinel

Scanners do not know your rules ("every resource has an `owner` tag", "databases only in private subnets", "no instance types bigger than X in dev"). Write them as policy as code:

- **Open Policy Agent (OPA)** with the Rego language, run against `terraform show -json` plan output with **Conftest**, or inside Kubernetes as **Gatekeeper**.
- **Kyverno**: Kubernetes-native policies written as YAML; validate, mutate (add defaults) and verify image signatures.
- **ValidatingAdmissionPolicy**: built into Kubernetes, rules in CEL, no extra controller.
- **HashiCorp Sentinel** or OPA in Terraform Cloud/Enterprise, if you use them.

Policies are code: keep them in a repository, unit-test them with passing and failing examples, version them, and roll them out in audit (warn) mode before enforcing.

### Protect state and the pipeline

Terraform state often contains secrets in plain text. Keep it in a remote backend with encryption, versioning and locking, restrict who can read it, and never commit it. OpenTofu can also encrypt state client-side. Applies run only from CI with short-lived federated credentials; humans get read-only access to production by default, with break-glass procedures that are logged ([9.6](../../09-delivery/06-pipeline-security/README.md)).

### Drift

When someone changes a resource in the console, code and reality diverge. Run a scheduled `plan` (with `-detailed-exitcode`) per stack and alert or open a PR when it is non-empty. Decide per resource whether to revert the change or import it into code.

## In practice

A Conftest policy on a Terraform plan (Rego v1 syntax):

```rego
# policy/terraform.rego
package main

import rego.v1

deny contains msg if {
  some rc in input.resource_changes
  rc.type == "aws_s3_bucket_public_access_block"
  some field in ["block_public_acls", "block_public_policy", "ignore_public_acls", "restrict_public_buckets"]
  not rc.change.after[field] == true
  msg := sprintf("%s: %s must be true", [rc.address, field])
}

deny contains msg if {
  some rc in input.resource_changes
  startswith(rc.type, "aws_")
  some action in rc.change.actions
  action in {"create", "update"}
  "tags" in object.keys(rc.change.after)     # only resources that support tags
  not rc.change.after.tags.owner
  msg := sprintf("%s: missing required tag 'owner'", [rc.address])
}
```

```bash
terraform plan -out tf.plan && terraform show -json tf.plan > plan.json
conftest test plan.json --policy policy/      # non-zero exit fails CI
checkov -f plan.json --framework terraform_plan --output sarif
```

## Production checklist

- [ ] A misconfiguration scanner runs in pre-commit and CI, with findings in the PR.
- [ ] Company rules are written as tested policies and enforced in CI.
- [ ] Organisation-level guardrails block the worst actions in every account.
- [ ] Kubernetes admission policies enforce pod security, image sources and signatures.
- [ ] State is remote, encrypted, versioned, locked and access-controlled.
- [ ] Applies run only from CI with federated credentials; drift is checked on a schedule.
- [ ] Exceptions are in code, with an owner, reason and expiry.

## Common mistakes

- **Scanning only after deploy.** Fixing a live resource is slower and riskier than fixing a pull request.
- **Enforcing hundreds of rules on day one.** Teams drown and add blanket skips. Start in audit mode with the rules that matter.
- **Untested policies.** A typo in Rego silently allows everything, or blocks every deploy.
- **State in Git or in a public bucket.** It contains secrets and a map of your infrastructure.
- **Console hotfixes never reconciled.** Drift accumulates until the next apply reverts a production fix.

## Summary

- Guardrails belong at four layers: CI, organisation policies, admission control and detection.
- Scanners catch known misconfigurations; policy as code captures your own rules.
- Test and version policies; roll out in audit mode, then enforce.
- Protect state, apply only from CI, and watch for drift.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Jimmy Ray, *Policy as Code: Improving Cloud Native Security* (O'Reilly, 2024).
- Yevgeniy Brikman, *Terraform: Up & Running*, 3rd edition (O'Reilly, 2022).
- [Open Policy Agent documentation](https://www.openpolicyagent.org/docs/), including the Terraform guide.

### Watch

- [Layered governance for your infrastructure with Kubernetes, OPA and Terraform](https://www.hashicorp.com/resources/layered-governance-for-your-infrastructure-with-kubernetes-opa-and-terraform) (FOSDEM 2021, on HashiCorp's site).

### Reference

- [Checkov](https://www.checkov.io/), [Trivy](https://trivy.dev/), [Conftest](https://www.conftest.dev/), [Kyverno](https://kyverno.io/), [Gatekeeper](https://open-policy-agent.github.io/gatekeeper/).
- AWS, [Service control policies](https://docs.aws.amazon.com/organizations/latest/userguide/orgs_manage_policies_scps.html).
