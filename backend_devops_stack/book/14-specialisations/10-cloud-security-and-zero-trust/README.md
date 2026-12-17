# 14.10 Cloud security and zero trust

> Track: **Deep** · Time: ~40 min · Prerequisites: [6.5 Secrets and identity](../../06-security/05-secrets-and-identity/README.md), [10.6 Well-architected reviews and landing zones](../../10-cloud-and-infrastructure/06-well-architected-and-landing-zones/README.md)
>
> You will be able to: apply the shared responsibility model, design zero trust access for people and workloads with policy decision and enforcement points, remove long-lived credentials with workload identity federation, lay out a security reference architecture across accounts, reason about IAM policy evaluation and privilege-escalation paths, build a data perimeter, manage keys, and detect and respond to cloud threats with runbooks.

## Why this matters

Most cloud breaches do not break encryption or hypervisors; they use a leaked access key, an over-privileged role, a public storage bucket or a forgotten admin panel. Cloud security engineers make identity the perimeter, keep configuration safe at scale, and detect misuse quickly. Zero trust is the architecture behind it: never grant access because a request comes from "inside the network"; verify every request explicitly, with least privilege, assuming breach.

## The essentials

### Shared responsibility

The provider secures the cloud (hardware, hypervisor, managed service internals); you secure what you put in it: identities and permissions, network exposure, data and encryption keys, workload configuration and code. The more managed the service, the less you own, but identity and data are always yours.

### Zero trust architecture

NIST SP 800-207 describes the model; Google's BeyondCorp (for people) and BeyondProd (for services) are well-known implementations.

```mermaid
flowchart LR
  User[Employee on laptop]:::client -->|"request with SSO token<br/>and device certificate"| PEP[Policy enforcement point:<br/>identity-aware proxy]:::infra
  Svc[orders-api workload]:::service -->|"mTLS with workload identity"| PEP2[Service mesh sidecar<br/>or gateway]:::infra
  PEP -->|"allow?"| PDP[Policy decision point]:::service
  PEP2 -->|"allow?"| PDP
  PDP -->|"reads"| Sig[(Signals: identity and groups,<br/>device posture, location,<br/>risk score, resource sensitivity)]:::data
  PDP -->|"allow, step-up MFA, or deny"| PEP
  PEP -->|"allowed, least privilege"| Admin[Internal admin app]:::service
  PEP2 -->|"allowed"| DB[(Orders database)]:::data
  PEP -.->|"unmanaged device or risky sign-in"| Deny[Denied and logged]:::risk
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Every request, from a person or a workload, passes an enforcement point that asks a policy decision point using identity, device and context; network location alone grants nothing.*

CISA's Zero Trust Maturity Model organises the work into pillars (identity, devices, networks, applications and workloads, data) with traditional, initial, advanced and optimal stages, which is useful for planning.

### Identity is the perimeter

- **People**: SSO with phishing-resistant MFA (passkeys, security keys), just-in-time elevation for admin roles, no shared accounts.
- **Workloads**: no static keys. Use cloud workload identities (IAM roles for service accounts, Azure workload identity, GKE workload identity) and **federation** for CI (GitHub Actions OIDC to cloud roles, [9.6](../../09-delivery/06-pipeline-security/README.md)) and across clouds.
- **Least privilege at scale**: generate policies from access logs (IAM Access Analyzer and equivalents), remove unused permissions, use permission boundaries and organisation guardrails ([10.6](../../10-cloud-and-infrastructure/06-well-architected-and-landing-zones/README.md)).

### Posture and detection

- **Posture management** (CSPM, part of CNAPP tools; open source options such as Prowler): continuously scan for public buckets, open security groups, unencrypted stores, admin roles without MFA.
- **Network**: private endpoints for managed services, no public databases, egress control, and identity-aware access instead of VPNs where possible.
- **Data**: encryption with customer-managed keys for sensitive data, key policies separating admins from users, data classification.
- **Detection**: audit logs everywhere into a central account, managed threat detection (GuardDuty, Defender for Cloud, Security Command Center), alerts on high-risk events (root login, disabling logging, new admin, unusual region), and runbooks for leaked credentials.

### A security reference architecture

A security reference architecture says which control lives at which layer, in which account, owned by whom, so every new workload inherits it instead of reinventing it. The cloud providers publish theirs (the AWS Security Reference Architecture, Microsoft's cybersecurity reference architectures, Google's enterprise foundations blueprint); the shape is the same.

```mermaid
flowchart TB
  subgraph org["Organisation root: guardrail policies (SCPs / Azure Policy / org policies)"]
    subgraph sec["Security OU"]
      tool["Security tooling account:<br/>delegated admin for threat detection,<br/>posture, access analyzer"]:::infra
      logs[("Log archive account:<br/>org-wide audit logs, immutable,<br/>separate admins")]:::data
    end
    subgraph infra["Infrastructure OU"]
      net["Network account:<br/>transit hub, egress firewall,<br/>DNS, private endpoints"]:::infra
      idp["Identity: SSO from the IdP,<br/>permission sets, no IAM users"]:::client
    end
    subgraph work["Workloads OU: prod / non-prod"]
      app["Application accounts:<br/>workload roles, KMS keys,<br/>private databases"]:::service
    end
  end
  app -->|"audit and flow logs"| logs
  net -->|"firewall and DNS logs"| logs
  tool -->|"reads findings from all accounts"| app
  tool -->|"queries"| logs
  idp -->|"short-lived role sessions"| app
  app -->|"egress only via"| net
  app -.->|"tries to disable logging"| deny["Denied by guardrail,<br/>alert raised"]:::risk
  logs -.->|"attacker with app admin<br/>cannot delete"| safe["Evidence survives"]:::note
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Logs and security tooling live in accounts that workload admins cannot touch, and organisation guardrails deny the actions no one should take; a compromised application account cannot erase the evidence.*

Mapping controls to layers makes gaps visible:

| Layer | Preventive control | Detective control | Example services (AWS / Azure / Google Cloud) |
| --- | --- | --- | --- |
| Organisation | Guardrail policies: allowed regions, no disabling of logs, no public sharing | Configuration rules and conformance packs | SCPs, AWS Config / Azure Policy / org policies, Security Command Center |
| Identity | SSO, phishing-resistant MFA, just-in-time admin, workload federation | Unused access and external access findings, risky sign-ins | IAM Identity Center, Access Analyzer / Entra ID, PIM / Cloud IAM, Recommender |
| Network | Private subnets, private endpoints, egress firewall, identity-aware proxy | Flow logs, DNS query logs | VPC endpoints, Network Firewall / Private Link, Azure Firewall / Private Service Connect, IAP |
| Workload | Hardened images, admission policies, runtime least privilege | Runtime threat detection, vulnerability scanning | Inspector, GuardDuty runtime / Defender for Containers / Artifact Analysis |
| Data | Encryption with managed keys, key policies, data perimeter, backups with locks | Data discovery and classification, key-usage logs | KMS, Macie / Key Vault, Purview / Cloud KMS, Sensitive Data Protection |
| Detection and response | Automated containment for high-confidence findings | Central audit logs, threat detection, SIEM | CloudTrail, GuardDuty, Security Hub / Activity Log, Defender, Sentinel / Audit Logs, SCC |

The commercial bundles have their own acronyms: **CSPM** (posture), **CIEM** (entitlements: who can do what), **CWPP** (workload protection), **DSPM** (where sensitive data is and who can reach it), all sold together as a **CNAPP**. Benchmarks give the checklist: the CIS Benchmarks for each cloud and NIST's Cybersecurity Framework 2.0, whose six functions (govern, identify, protect, detect, respond, recover) are a good way to check a programme has no missing half.

### How IAM decides, and how it is abused

Cloud permission systems differ in detail but share an evaluation logic. In AWS, a request is allowed only if nothing denies it explicitly and every applicable layer allows it: organisation guardrails (SCPs and resource control policies), the resource's own policy, permission boundaries, session policies and the identity's policies. **An explicit deny anywhere wins**; an allow is necessary at each layer that applies. Two consequences matter for design: guardrails can only take permissions away, never grant them, so they are safe to apply broadly; and a resource policy can grant access to another account, which is how cross-account access, and cross-account mistakes, happen.

Conditions turn coarse permissions into fine ones: `aws:PrincipalOrgID` (only principals from our organisation), `aws:SourceVpce` (only through our endpoint), `aws:SourceArn` and `aws:SourceAccount` on service roles (which prevents the **confused deputy**, where a service acting for another customer is tricked into using your role), `sts:ExternalId` for third parties assuming a role, and tags for **attribute-based access control** (a role may touch resources whose `team` tag matches its own), which scales better than one policy per resource.

Attackers who gain a foothold look for **privilege-escalation paths**: permissions that let a weak identity become a strong one without ever being granted admin directly.

```mermaid
flowchart LR
  leak["Leaked CI key with<br/>iam:PassRole + lambda:CreateFunction"]:::risk
  fn["New function that runs<br/>as an existing admin role"]:::service
  admin["Admin credentials<br/>inside the function"]:::risk
  acct["Full account control"]:::risk
  pol["iam:CreatePolicyVersion<br/>on its own policy"]:::risk
  guard1["PassRole limited to<br/>named roles (condition)"]:::infra
  guard2["Permission boundary on<br/>roles CI may create"]:::infra
  guard3["CIEM / access analyzer<br/>finds the path first"]:::infra
  leak -->|"create function, pass admin role"| fn
  fn -->|"invoke"| admin
  admin -->|"anything"| acct
  leak -->|"or rewrite own policy to *"| pol
  pol -->|"new default version"| acct
  guard1 -.->|"blocks"| fn
  guard2 -.->|"caps what new roles can do"| pol
  guard3 -.->|"reports before attackers use it"| leak
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*A permission that lets an identity create compute and attach a role is as strong as the strongest role it can attach; constrain PassRole and policy edits, and let tooling find the paths.*

The dangerous permissions are well known: passing roles to new compute (`iam:PassRole` with any create-function or run-instance action), editing policies or creating new policy versions, creating access keys or login profiles for other users, updating a role's trust policy, and anything that writes to the code or configuration that a more privileged identity runs (a deployment bucket, a container image, a CI workflow). Treat these as admin-equivalent in reviews.

### Workload identity beyond one cloud

Inside Kubernetes, pods get cloud identities from their service account (EKS Pod Identity or IAM roles for service accounts, AKS and GKE workload identity), so no node-wide role is shared by every pod. Between services, **SPIFFE** defines a standard workload identity (`spiffe://acme.example/ns/orders/sa/orders-api`) carried in short-lived X.509 certificates or JWTs; SPIRE issues them after attesting the workload (which node, which Kubernetes service account), and service meshes use the same idea for automatic mutual TLS. Authorisation then says "orders-api may call payments on POST /charges", not "10.0.3.0/24 may reach port 8443". Across clouds and to SaaS, the pattern is always the same: exchange a short-lived token issued to the workload for short-lived credentials in the other system, through OIDC federation, never a copied key.

### The data perimeter

Zero trust for data asks three questions on every access: is it **our identity**, to **our resource**, from **our network**? AWS formalises this as a data perimeter built from three guardrail families: resource policies that only admit principals from your organisation (`aws:PrincipalOrgID`), endpoint and identity policies that only allow access to resources in your organisation (`aws:ResourceOrgID`), and conditions that require requests to come through your VPC endpoints or corporate IP ranges (`aws:SourceVpce`, `aws:SourceIp`), with exceptions for AWS services acting on your behalf. With it, a stolen credential used from an attacker's laptop fails the network condition, and an insider cannot copy data to a bucket in a personal account because the endpoint policy refuses resources outside the organisation. Azure and Google Cloud reach the same goal with Private Link plus network rules, and with VPC Service Controls perimeters.

### Keys and encryption

Encryption at rest is a checkbox; **key management** is the control. Managed key services use **envelope encryption**: data is encrypted with a data key, the data key is encrypted by a key-encryption key that never leaves the hardware security module, and every use of that key is logged. The key policy, not only IAM, decides who can use and who can administer the key; keep those roles apart, so the administrators of a database cannot decrypt its backups without the key owners. Customer-managed keys give you revocation (disable the key and the data is unreadable), separate audit trails and per-tenant keys for SaaS isolation ([13.1](../../13-saas/01-multi-tenancy/README.md)). Bring-your-own-key and external key stores add control at the price of availability: if your external key service is down, so is every service that needs it.

### Respond to a leaked credential

The most common cloud incident has a runbook you should be able to execute half asleep.

```mermaid
sequenceDiagram
  autonumber
  participant D as Detection (GuardDuty / secret scanner)
  participant O as On-call
  participant IAM as IAM
  participant L as Audit logs
  participant A as Affected resources
  D->>O: Alert: key AKIA... used from unknown ASN / found in a public repo
  O->>IAM: Deactivate the key, attach deny-all policy to the principal
  O->>IAM: Revoke active sessions (deny tokens issued before now)
  O->>L: Query every call by that key since its creation
  L-->>O: Created a user, launched 40 GPU instances, read two buckets
  O->>A: Snapshot and isolate instances, delete attacker-created users and keys
  O->>A: Check data access: which objects were read, notify per policy
  O->>IAM: Rotate dependent secrets, replace the key with federation
  Note over O,A: Postmortem: how was it leaked, why was it long-lived, which guardrail would have limited it
```

*Contain first (disable the key and revoke sessions, because deleting a key does not end sessions already issued), then scope with the audit log, then eradicate and fix the cause.*

Automate the first two steps for high-confidence findings (a key posted publicly, credentials used from a known-malicious address) with an event rule that triggers a function, and keep a human in the loop for anything ambiguous. Run the runbook as a game day at least once a year.

## In practice

GitHub Actions deploying to AWS with OIDC federation instead of stored keys; the role trusts only one repository and branch:

```json
{
  "Effect": "Allow",
  "Principal": { "Federated": "arn:aws:iam::123456789012:oidc-provider/token.actions.githubusercontent.com" },
  "Action": "sts:AssumeRoleWithWebIdentity",
  "Condition": {
    "StringEquals": {
      "token.actions.githubusercontent.com:aud": "sts.amazonaws.com",
      "token.actions.githubusercontent.com:sub": "repo:acme/orders-api:ref:refs/heads/main"
    }
  }
}
```

A leaked workflow log now reveals no reusable secret, and a fork or another branch cannot assume the role.

Two organisation guardrails that every account inherits (service control policies): nobody may turn off audit logging or threat detection, and nothing runs outside the approved regions except global services:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "ProtectSecurityTooling",
      "Effect": "Deny",
      "Action": ["cloudtrail:StopLogging", "cloudtrail:DeleteTrail", "guardduty:DeleteDetector",
                 "guardduty:DisassociateFromAdministratorAccount", "config:StopConfigurationRecorder"],
      "Resource": "*",
      "Condition": { "ArnNotLike": { "aws:PrincipalArn": "arn:aws:iam::*:role/SecurityBreakGlass" } }
    },
    {
      "Sid": "ApprovedRegionsOnly",
      "Effect": "Deny",
      "NotAction": ["iam:*", "organizations:*", "sts:*", "support:*", "cloudfront:*", "route53:*"],
      "Resource": "*",
      "Condition": { "StringNotEquals": { "aws:RequestedRegion": ["eu-west-1", "eu-central-1"] } }
    }
  ]
}
```

A data-perimeter bucket policy: only principals of our organisation, only through our VPC endpoint, except AWS services acting for us:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "OnlyOurOrganisation",
      "Effect": "Deny",
      "Principal": "*",
      "Action": "s3:*",
      "Resource": ["arn:aws:s3:::acme-orders-exports", "arn:aws:s3:::acme-orders-exports/*"],
      "Condition": {
        "StringNotEqualsIfExists": { "aws:PrincipalOrgID": "o-abc123example" },
        "BoolIfExists": { "aws:PrincipalIsAWSService": "false" }
      }
    },
    {
      "Sid": "OnlyThroughOurEndpoint",
      "Effect": "Deny",
      "Principal": "*",
      "Action": "s3:*",
      "Resource": ["arn:aws:s3:::acme-orders-exports", "arn:aws:s3:::acme-orders-exports/*"],
      "Condition": {
        "StringNotEqualsIfExists": { "aws:SourceVpce": "vpce-0a1b2c3d4e5f67890" },
        "BoolIfExists": { "aws:PrincipalIsAWSService": "false", "aws:ViaAWSService": "false" }
      }
    }
  ]
}
```

Both policies only deny, so they cannot accidentally grant access; test them in a sandbox account first, because a wrong region list or endpoint id locks out legitimate traffic as effectively as attackers.

## Production checklist

- [ ] No long-lived access keys exist for people or CI; workloads use federated identities.
- [ ] Admin access is just-in-time, with phishing-resistant MFA.
- [ ] Internal applications are behind an identity-aware proxy, not only a VPN.
- [ ] Posture scanning runs continuously across all accounts with owners for findings.
- [ ] Managed databases and storage use private endpoints and encryption with controlled keys.
- [ ] Threat detection alerts reach an on-call responder with leaked-credential and compromised-role runbooks.
- [ ] Audit logs from every account land in a separate log-archive account that workload admins cannot modify.
- [ ] Organisation guardrails deny disabling security tooling and using unapproved regions.
- [ ] PassRole, policy editing and trust-policy changes are restricted and treated as admin-equivalent in reviews.
- [ ] Sensitive buckets and keys enforce a data perimeter: our principals, our resources, our networks.
- [ ] Key administrators and key users are different roles, and key usage is logged.
- [ ] The leaked-credential runbook has been rehearsed in a game day this year.

## Common mistakes

- **"It is internal, so it is safe."** Flat networks let one compromised pod reach everything.
- **Wildcard IAM policies.** `"Action": "*"` on a CI role turns a pipeline compromise into an account takeover.
- **OIDC trust without a subject condition.** Any repository on the platform could assume the role.
- **Findings without owners.** Thousands of posture alerts nobody fixes.
- **Deleting a leaked key and calling it done.** Sessions issued before deletion stay valid until they expire; revoke them and read the audit log to see what was done.
- **Ignoring escalation paths.** A role without admin rights but with `iam:PassRole` and the right create permission is admin.
- **Logs in the account they protect.** An attacker with admin in that account deletes them first.
- **Guardrails untested before rollout.** A region or endpoint deny with a typo blocks production; trial it on a sandbox organisational unit.

## Summary

- You own identity, configuration and data in the cloud, whatever the service.
- Zero trust verifies every request with identity, device and context through enforcement and decision points.
- Replace static credentials with workload identity and federation.
- Combine continuous posture management with central logging and threat detection.
- A reference architecture places controls per layer and per account: separate security tooling and log archive accounts, organisation guardrails, SSO only.
- An explicit deny anywhere wins in IAM; guardrails only remove permissions. Find and constrain escalation paths (PassRole, policy edits, trust changes).
- A data perimeter checks identity, resource and network on every access; key policies separate key admins from key users.
- For a leaked credential: contain (disable, revoke sessions), scope with the audit log, eradicate, then fix the cause.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- NIST, [SP 800-207 Zero Trust Architecture](https://csrc.nist.gov/pubs/sp/800/207/final) (2020).
- Razi Rais, Christina Morillo, Evan Gilman and Doug Barth, *Zero Trust Networks*, 2nd edition (O'Reilly, 2024).
- CISA, [Zero Trust Maturity Model](https://www.cisa.gov/zero-trust-maturity-model).
- Google, [BeyondCorp research papers](https://research.google/pubs/beyondcorp-a-new-approach-to-enterprise-security/).
- AWS, [Building a data perimeter on AWS](https://docs.aws.amazon.com/whitepapers/latest/building-a-data-perimeter-on-aws/perimeter-overview.html) (whitepaper).
- NIST, [Cybersecurity Framework 2.0](https://www.nist.gov/cyberframework) (2024).

### Watch

- [BeyondProd: the origin of cloud-native security at Google](https://www.usenix.org/conference/enigma2020/presentation/baker) (USENIX Enigma 2020).

### Reference

- [AWS IAM policy evaluation logic](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_policies_evaluation-logic.html), [SPIFFE and SPIRE](https://spiffe.io/docs/latest/spiffe-about/overview/), [CIS Benchmarks](https://www.cisecurity.org/cis-benchmarks), [Google Cloud VPC Service Controls](https://cloud.google.com/vpc-service-controls/docs/overview).
- [GitHub Actions OIDC](https://docs.github.com/en/actions/security-for-github-actions/security-hardening-your-deployments/about-security-hardening-with-openid-connect), [Prowler](https://docs.prowler.com/), [AWS security reference architecture](https://docs.aws.amazon.com/prescriptive-guidance/latest/security-reference-architecture/welcome.html).
