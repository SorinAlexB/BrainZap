# 6.5 Secrets, workload identity and human access

> Track: **Core** · Time: ~20 min · Prerequisites: [6.1 Application security and the OWASP Top 10](../01-application-security/README.md)
>
> You will be able to: keep secrets out of code, images and logs, choose a secrets manager and rotation strategy, replace stored keys with workload identity, and give people just enough access, for just long enough.

## Why this matters

Leaked credentials are among the most common initial access routes in breach reports, and the leaks are rarely sophisticated: an API key committed to a public repository, a `.env` file baked into a container image, a token printed in CI logs, an engineer's laptop with standing admin rights to production. Fewer stored secrets and less standing access mean fewer things to leak and a smaller blast radius when something does.

## The essentials

### Where secrets must never be

In source code, in git history, in container images, in CI logs, in application logs, in error messages, in URLs (they end up in access logs), in tickets and chat. Run a secret scanner (gitleaks, trufflehog, or your forge's built-in push protection) on every push. If a secret was ever committed, treat it as leaked: **rotate it**; deleting the commit is not enough.

### Where secrets should live

| Option | Good for | Notes |
| --- | --- | --- |
| Cloud secrets manager (AWS Secrets Manager, GCP Secret Manager, Azure Key Vault) | Most cloud workloads | Access via the workload's cloud identity, audited, supports rotation |
| HashiCorp Vault or OpenBao | Multi-cloud, dynamic secrets | Can issue short-lived database credentials on demand |
| Kubernetes Secrets | Delivery into pods | Base64, not encryption: enable encryption at rest, restrict RBAC, or sync from an external manager (External Secrets Operator) |
| Encrypted files in git (SOPS, Sealed Secrets) | GitOps workflows | Decryption keys must be protected separately |

### Prefer no secret at all

The best secret is one that does not exist. Workload identity lets a service authenticate to the cloud with an identity the platform injects (IAM roles for service accounts, GKE Workload Identity, Azure managed identities) and CI to deploy with OpenID Connect federation instead of stored cloud keys. Short-lived credentials issued per use beat long-lived ones.

### Rotation

Every secret needs an owner and a rotation procedure that has been executed at least once. Rotate without downtime by supporting two valid credentials at a time: add the new one, switch clients, remove the old one.

### Identity for workloads and for people

```mermaid
flowchart LR
  subgraph CI["CI pipeline"]
    JOB[Deploy job]:::infra
  end
  subgraph RUN["Runtime"]
    POD[orders pod with service account]:::service
  end
  subgraph PEOPLE["Engineers"]
    ENG[Engineer]:::client
  end
  IDP[Identity provider: SSO with MFA]:::note
  CLOUD[Cloud IAM / STS]:::infra
  SM[(Secrets manager)]:::data
  DB[(Database)]:::data
  JOB -->|"OIDC token from the CI platform"| CLOUD
  POD -->|"platform-injected identity"| CLOUD
  CLOUD -->|"short-lived credentials, scoped role"| JOB
  CLOUD -->|"short-lived credentials"| POD
  POD -->|"read only its own secrets"| SM
  POD -->|"own DB user, own schema"| DB
  ENG -->|"SSO + MFA"| IDP
  IDP -->|"just-in-time role, approved, expires in 1 h, logged"| CLOUD
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*No arrow carries a long-lived key: CI and pods exchange platform identities for short-lived credentials, and people get time-boxed, approved roles through single sign-on.*

**Human access** follows the same rules. Everyone signs in through one identity provider with single sign-on and phishing-resistant MFA (passkeys or security keys). Nobody has standing admin rights to production: access is requested **just in time**, approved, limited in time and logged. Shared accounts are replaced by named ones. A **break-glass** account exists for when the identity provider is down, stored offline, alerting on every use. Review access every quarter and remove leavers the same day, driven by the HR system rather than by memory.

The software supply chain (dependencies, builds, signing) is the other half of keeping code you did not write from running with your privileges: see [6.7](../07-software-supply-chain/README.md).

### Least privilege, everywhere

Each service gets its own identity and only the permissions it needs: its own database user with access to its own schema, its own cloud role. Then a leaked credential opens one door, not all of them.

## In practice

```bash
# Scan the repository history for secrets before it is pushed anywhere
gitleaks detect --source . --redact
```

GitHub Actions deploying to AWS with OIDC federation instead of stored keys:

```yaml
permissions:
  id-token: write        # allow the job to request an OIDC token
  contents: read
steps:
  - uses: aws-actions/configure-aws-credentials@<pinned-sha>
    with:
      role-to-assume: arn:aws:iam::123456789012:role/orders-deploy   # trust policy limits it to this repo and branch
      aws-region: eu-west-1
  - run: aws ecs update-service --cluster prod --service orders --force-new-deployment
```

The role's trust policy should only accept tokens whose subject names this repository and the protected main branch, so a fork or another branch cannot assume it.

## Production checklist

- [ ] Secret scanning runs on every push, with push protection where available.
- [ ] Secrets come from a secrets manager or workload identity, never from code or images.
- [ ] Every secret has an owner and a tested rotation procedure.
- [ ] CI deploys with OIDC federation, not long-lived cloud keys.
- [ ] People use SSO with phishing-resistant MFA; production access is just in time, time-limited and logged.
- [ ] A break-glass account exists, is stored offline, and alerts on use.
- [ ] Access reviews run quarterly; leavers lose access the same day.
- [ ] Each service has its own least-privilege identity.

## Common mistakes

- **Deleting a leaked secret from git instead of rotating it.** Forks, caches and clones still have it.
- **`.env` copied into the image.** Anyone with pull access has your credentials.
- **Kubernetes Secrets treated as encrypted.** They are base64 unless encryption at rest is configured.
- **Standing admin access.** Every engineer's laptop becomes a path to production; use just-in-time roles.
- **One shared admin credential for all services.** One leak, total compromise.

## Summary

- Secrets never go in code, images, logs or URLs; scan for them on every push and rotate on leak.
- Use a secrets manager, and better, workload identity and OIDC federation so there is no stored secret.
- People get access through SSO and MFA, just in time and time-limited; keep a monitored break-glass path.
- Least privilege per service limits the blast radius of any leak.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- OWASP, [Secrets Management Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html).
- Evan Gilman and Doug Barth, *Zero Trust Networks* (O'Reilly, 2017); a 2nd edition with Razi Rais and Christina Morillo followed in 2024.
- Google, [BeyondCorp](https://cloud.google.com/beyondcorp) and its research papers (2014 onwards), on access based on identity and device instead of network location.

### Watch

- HashiCorp, talks on Vault dynamic secrets on the [HashiCorp YouTube channel](https://www.youtube.com/@HashiCorp).

### Reference

- GitHub, [OpenID Connect in GitHub Actions](https://docs.github.com/actions/deployment/security-hardening-your-deployments/about-security-hardening-with-openid-connect).
- AWS, [IAM roles for service accounts (EKS)](https://docs.aws.amazon.com/eks/latest/userguide/iam-roles-for-service-accounts.html); Google Cloud, [Workload Identity Federation](https://cloud.google.com/iam/docs/workload-identity-federation); Azure, [managed identities](https://learn.microsoft.com/entra/identity/managed-identities-azure-resources/overview).
- [HashiCorp Vault](https://developer.hashicorp.com/vault/docs) and [OpenBao](https://openbao.org/docs/) documentation; [External Secrets Operator](https://external-secrets.io/).
