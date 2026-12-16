# 14.11 AppSec and supply-chain security in depth

> Track: **Deep** · Time: ~20 min · Prerequisites: [6.6 Code security in the pipeline](../../06-security/06-code-security-in-the-pipeline/README.md), [6.7 Software supply chain](../../06-security/07-software-supply-chain/README.md)
>
> You will be able to: run an application security programme measured with OWASP SAMM, verify applications against ASVS, scale security through champions and paved roads, and harden the software supply chain with SLSA provenance, keyless signing, SBOMs and VEX.

## Why this matters

Application security engineers make sure the software an organisation writes and consumes is hard to break. The Core chapters covered the tools; this specialisation covers the programme: hundreds of developers, thousands of dependencies, a few security engineers. The job mixes threat modelling and design reviews, tuning scanners until developers trust them, finding and fixing vulnerability classes rather than single bugs, and securing the path code takes from a laptop to production. Since attacks such as SolarWinds, the xz backdoor and the March 2025 compromise of the tj-actions/changed-files GitHub Action, supply chain security has become a large part of the role.

## The essentials

### A measurable programme

- **OWASP SAMM** (Software Assurance Maturity Model) scores practices across governance, design, implementation, verification and operations, so you can set targets and show progress. BSIMM offers a descriptive comparison with other organisations.
- **OWASP ASVS** (version 5.0, released May 2025, as of December 2026) lists verifiable requirements at three levels; pick a level per application by risk and use it for design reviews, tests and pentest scopes.
- **Security champions**: one trained developer per team who threat-models, triages findings and brings questions early.
- **Paved roads**: secure defaults in frameworks and templates ([14.2](../02-platform-engineering/README.md)), so whole vulnerability classes disappear (auto-escaping templates, parameterised queries only, a central authorisation library).

### Scaling tools without drowning developers

- Tune SAST rules to the codebase and turn off noisy ones; write custom rules (Semgrep, CodeQL) for your own dangerous patterns.
- Use **reachability analysis** for dependency findings: a vulnerable function never called is lower priority.
- Gate merges only on high-confidence, high-severity findings; everything else goes to a tracked backlog with SLAs ([6.10](../../06-security/10-vulnerability-management/README.md)).
- Measure mean time to remediate and false positive rate, not finding counts.

### Supply-chain security

```mermaid
flowchart LR
  Src[Source: protected branches,<br/>signed commits, required review]:::service -->|"trusted trigger"| Build[Isolated, ephemeral build<br/>on hosted runner]:::infra
  Deps[(Dependencies: lockfiles,<br/>proxy registry, pinned actions)]:::data -->|"verified hashes"| Build
  Build -->|"SLSA provenance,<br/>SBOM, keyless signature"| Art[(Artifact registry)]:::data
  Art -->|"verify signature and<br/>provenance at admission"| Deploy[Kubernetes deploy]:::infra
  Att1[Compromised maintainer<br/>or typosquat]:::risk -.->|"blocked by pinning, proxy,<br/>and review of new deps"| Deps
  Att2[Tampered build or<br/>poisoned pipeline]:::risk -.->|"detected: provenance does<br/>not match trusted builder"| Deploy
  Att3[Leaked registry token]:::risk -.->|"unsigned image rejected"| Deploy
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Each stage of the path from source to deployment has its own threats; provenance and signature verification at admission tie the stages together so tampering anywhere is caught.*

- **SLSA** (Supply-chain Levels for Software Artifacts) Build track levels require provenance (L1), a hosted build platform that signs it (L2), and hardened, isolated builds (L3).
- **Sigstore**: keyless signing with short-lived certificates tied to a workload identity (cosign, Fulcio, Rekor transparency log); GitHub artifact attestations build on it.
- **SBOM and VEX**: SBOMs (CycloneDX or SPDX) list components; VEX statements say whether a known vulnerability actually affects your product, cutting noise for customers.
- **Dependency intake**: a proxy registry, a policy for adding dependencies (maintenance, popularity, scorecard results from OpenSSF Scorecard), and pinning third-party CI actions by commit SHA ([9.6](../../09-delivery/06-pipeline-security/README.md)).

## In practice

Signing and verifying an image keylessly in CI and at deploy time:

```bash
# In CI (GitHub Actions with id-token: write), sign by digest
cosign sign --yes ghcr.io/acme/orders-api@${DIGEST}
cosign attest --yes --type cyclonedx --predicate sbom.cdx.json ghcr.io/acme/orders-api@${DIGEST}

# Anywhere, verify the signer identity, not just that a signature exists
cosign verify ghcr.io/acme/orders-api@${DIGEST} \
  --certificate-identity-regexp '^https://github.com/acme/orders-api/.github/workflows/release.yml@refs/heads/main$' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

Enforce the same identity check at admission with Kyverno or Sigstore's policy-controller, so only images built by the release workflow on `main` run in production.

## Production checklist

- [ ] SAMM scores are measured yearly with targets per practice.
- [ ] Each application has an ASVS level, and design reviews and tests use it.
- [ ] Every team has a trained security champion.
- [ ] Scanners are tuned, block only high-confidence issues, and track time to remediate.
- [ ] Builds produce SLSA provenance and SBOMs; images are signed keylessly and verified at admission against an expected identity.
- [ ] New dependencies pass an intake policy and come through a proxy registry.

## Common mistakes

- **Counting findings as success.** Thousands of unfixed alerts mean the programme is failing.
- **Verifying that a signature exists, not who signed.** Any attacker can sign with their own identity.
- **Security as a gate at the end.** Late findings are expensive and resented; shift left with champions.
- **SBOMs nobody reads.** Connect them to vulnerability monitoring and VEX.

## Summary

- Run AppSec as a measured programme (SAMM, ASVS) scaled through champions and paved roads.
- Tune tools for trust and prioritise by reachability and risk.
- Secure the supply chain end to end with SLSA provenance, keyless signing, SBOMs, VEX and dependency intake.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Tanya Janca, *Alice and Bob Learn Application Security* (Wiley, 2020).
- [OWASP SAMM](https://owaspsamm.org/) and [OWASP ASVS](https://owasp.org/www-project-application-security-verification-standard/).
- [SLSA specification](https://slsa.dev/spec/) and [Sigstore documentation](https://docs.sigstore.dev/).

### Watch

- Dan Lorenc, [The past, present, and future of supply chain security](https://learning.acm.org/techtalks/chainsecurity) (ACM TechTalk).

### Reference

- [OpenSSF Scorecard](https://scorecard.dev/), [CycloneDX](https://cyclonedx.org/), [OpenVEX](https://github.com/openvex/spec), [Kyverno](https://kyverno.io/docs/).
