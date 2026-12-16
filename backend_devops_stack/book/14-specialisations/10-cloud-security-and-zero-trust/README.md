# 14.10 Cloud security and zero trust

> Track: **Deep** · Time: ~20 min · Prerequisites: [6.5 Secrets and identity](../../06-security/05-secrets-and-identity/README.md), [10.6 Well-architected reviews and landing zones](../../10-cloud-and-infrastructure/06-well-architected-and-landing-zones/README.md)
>
> You will be able to: apply the shared responsibility model, design zero trust access for people and workloads with policy decision and enforcement points, remove long-lived credentials with workload identity federation, and detect and respond to cloud threats.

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

## Production checklist

- [ ] No long-lived access keys exist for people or CI; workloads use federated identities.
- [ ] Admin access is just-in-time, with phishing-resistant MFA.
- [ ] Internal applications are behind an identity-aware proxy, not only a VPN.
- [ ] Posture scanning runs continuously across all accounts with owners for findings.
- [ ] Managed databases and storage use private endpoints and encryption with controlled keys.
- [ ] Threat detection alerts reach an on-call responder with leaked-credential and compromised-role runbooks.

## Common mistakes

- **"It is internal, so it is safe."** Flat networks let one compromised pod reach everything.
- **Wildcard IAM policies.** `"Action": "*"` on a CI role turns a pipeline compromise into an account takeover.
- **OIDC trust without a subject condition.** Any repository on the platform could assume the role.
- **Findings without owners.** Thousands of posture alerts nobody fixes.

## Summary

- You own identity, configuration and data in the cloud, whatever the service.
- Zero trust verifies every request with identity, device and context through enforcement and decision points.
- Replace static credentials with workload identity and federation.
- Combine continuous posture management with central logging and threat detection.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- NIST, [SP 800-207 Zero Trust Architecture](https://csrc.nist.gov/pubs/sp/800/207/final) (2020).
- Razi Rais, Christina Morillo, Evan Gilman and Doug Barth, *Zero Trust Networks*, 2nd edition (O'Reilly, 2024).
- CISA, [Zero Trust Maturity Model](https://www.cisa.gov/zero-trust-maturity-model).
- Google, [BeyondCorp research papers](https://research.google/pubs/beyondcorp-a-new-approach-to-enterprise-security/).

### Watch

- [BeyondProd: the origin of cloud-native security at Google](https://www.usenix.org/conference/enigma2020/presentation/baker) (USENIX Enigma 2020).

### Reference

- [GitHub Actions OIDC](https://docs.github.com/en/actions/security-for-github-actions/security-hardening-your-deployments/about-security-hardening-with-openid-connect), [Prowler](https://docs.prowler.com/), [AWS security reference architecture](https://docs.aws.amazon.com/prescriptive-guidance/latest/security-reference-architecture/welcome.html).
