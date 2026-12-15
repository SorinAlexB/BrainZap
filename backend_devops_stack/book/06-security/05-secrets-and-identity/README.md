# 6.5 Secrets, workload identity and human access

> Track: **Core** · Time: ~35 min · Prerequisites: [6.1 Application security and the OWASP Top 10](../01-application-security/README.md)
>
> You will be able to: keep secrets out of code, images and logs, choose a secrets manager and rotation strategy, and secure dependencies and builds with lock files, scanning, SBOMs, signing and provenance.

## Why this matters

Leaked credentials are among the most common initial access routes in breach reports, and the leaks are rarely sophisticated: an API key committed to a public repository, a `.env` file baked into a container image, a token printed in CI logs. The supply chain is the other door: the xz Utils backdoor (discovered March 2024) and many malicious npm and PyPI packages show that code you did not write runs with your service's privileges. "Software supply chain failures" is A03 in the OWASP Top 10:2025.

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

### The software supply chain

```mermaid
flowchart LR
  S[Source] --> D[Dependencies] --> B[Build] --> A[Artifact / image] --> R[Registry] --> P[Deploy]
```

Each arrow is an attack point. Controls, from cheapest:

1. **Lock files and pinning.** Commit lock files (`package-lock.json`, `poetry.lock`, `go.sum`); install from them in CI (`npm ci`). Pin base images and CI actions by digest or commit SHA, not mutable tags.
2. **Dependency scanning.** Dependabot, Renovate, OSV-Scanner or similar; fix critical vulnerabilities on a schedule; prefer fewer, well-maintained dependencies.
3. **Minimal images.** Distroless or slim base images contain fewer packages to be vulnerable (chapter 11.2). Scan images in CI and in the registry (Trivy, Grype).
4. **SBOM.** A software bill of materials (SPDX or CycloneDX format) lists every component in an artifact, so when the next vulnerability lands you can answer "where do we run it?" in minutes.
5. **Signing.** Sign images and artifacts, for example with Sigstore's cosign using keyless signing tied to the CI identity, and verify signatures at deploy time (an admission policy in Kubernetes).
6. **Provenance.** SLSA (Supply-chain Levels for Software Artifacts) defines levels of build integrity: builds on a hosted platform, producing signed provenance that says what source and build produced the artifact, so tampering is detectable.
7. **Harden CI.** Least-privilege tokens per job, no secrets for pull requests from forks, protected branches, required reviews (chapter 11.1).

### Least privilege, everywhere

Each service gets its own identity and only the permissions it needs: its own database user with access to its own schema, its own cloud role. Then a leaked credential opens one door, not all of them.

## In practice

```bash
# Scan the repository history for secrets
gitleaks detect --source . --redact
# Scan a container image for known vulnerabilities and generate an SBOM
trivy image --severity HIGH,CRITICAL ghcr.io/example/orders:1.4.2
syft ghcr.io/example/orders:1.4.2 -o cyclonedx-json > sbom.json
# Keyless signing and verification with Sigstore cosign (in CI with OIDC)
cosign sign ghcr.io/example/orders@sha256:<digest>
cosign verify ghcr.io/example/orders@sha256:<digest> \
  --certificate-identity-regexp 'https://github.com/example/orders/' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

## Production checklist

- [ ] Secret scanning runs on every push, with push protection where available.
- [ ] Secrets come from a secrets manager or workload identity, never from code or images.
- [ ] Every secret has an owner and a tested rotation procedure.
- [ ] CI deploys with OIDC federation, not long-lived cloud keys.
- [ ] Lock files are committed and used; base images and CI actions are pinned by digest or SHA.
- [ ] Dependencies and images are scanned; criticals have a fix deadline.
- [ ] Each release has an SBOM; images are signed and verified at deploy.
- [ ] Each service has its own least-privilege identity.

## Common mistakes

- **Deleting a leaked secret from git instead of rotating it.** Forks, caches and clones still have it.
- **`.env` copied into the image.** Anyone with pull access has your credentials.
- **Kubernetes Secrets treated as encrypted.** They are base64 unless encryption at rest is configured.
- **Mutable tags.** `FROM node:latest` or `uses: some/action@v1` can change under you.
- **One shared admin credential for all services.** One leak, total compromise.

## Summary

- Secrets never go in code, images, logs or URLs; scan for them on every push and rotate on leak.
- Use a secrets manager, and better, workload identity and OIDC federation so there is no stored secret.
- Pin and lock dependencies, scan them, and keep images minimal.
- SBOMs answer "where do we run this vulnerable component?"; signing and SLSA provenance make tampering detectable.
- Least privilege per service limits the blast radius of any leak.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Liz Rice, *Container Security* (O'Reilly, 2020). How containers isolate, and how images and runtimes are attacked.
- OpenSSF, [Concise Guide for Developing More Secure Software](https://best.openssf.org/Concise-Guide-for-Developing-More-Secure-Software) and [Concise Guide for Evaluating Open Source Software](https://best.openssf.org/Concise-Guide-for-Evaluating-Open-Source-Software).
- Russ Cox, [Timeline of the xz open source attack](https://research.swtch.com/xz-timeline) (2024). A detailed case study of a supply chain attack.

### Watch

- [CNCF YouTube channel](https://www.youtube.com/@cncf): talks from SupplyChainSecurityCon and KubeCon on Sigstore, SLSA and SBOMs.

### Reference

- [SLSA specification](https://slsa.dev/).
- [Sigstore documentation](https://docs.sigstore.dev/).
- [OWASP Secrets Management Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html).
- [CycloneDX](https://cyclonedx.org/) and [SPDX](https://spdx.dev/) SBOM standards.
- GitHub, [Secure use reference for GitHub Actions](https://docs.github.com/en/actions/reference/security/secure-use) (formerly "Security hardening for GitHub Actions").
