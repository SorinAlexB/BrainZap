# 6.7 Software supply chain: SCA, SBOMs, signing and provenance

> Track: **Core** · Time: ~20 min · Prerequisites: [6.5 Secrets, workload identity and human access](../05-secrets-and-identity/README.md), [9.1 Containers and Docker](../../09-delivery/01-containers-and-docker/README.md)
>
> You will be able to: control what goes into your builds (lock files, pinning, trusted registries), scan dependencies and images and act on the results, produce an SBOM for every release, sign artifacts and verify them at deploy time, and explain what SLSA provenance proves.

## Why this matters

Most of the code you ship was written by someone else. The xz Utils backdoor (discovered March 2024), the event-stream npm compromise (2018), the SolarWinds build-system attack (2020) and a steady stream of typosquatted PyPI and npm packages all used the same door: code or builds you trusted. "Software supply chain failures" is A03 in the OWASP Top 10:2025. The defences are mostly cheap, and almost all of them run in CI.

## The essentials

### The chain and where it is attacked

```mermaid
flowchart LR
  SRC[Source repo]:::service -->|"commit"| BUILD[CI build]:::infra
  DEP[(Package registries:<br/>npm, PyPI, Maven, Go)]:::data -->|"dependencies"| BUILD
  BASE[(Base images)]:::data -->|"FROM"| BUILD
  BUILD -->|"image + SBOM + signature + provenance"| REG[(Your registry)]:::data
  REG -->|"pull by digest"| ADM{"Deploy-time policy:<br/>signed by our CI? provenance ok?"}:::infra
  ADM -->|"yes"| RUN[Production]:::service
  ADM -->|"no"| REJ[Rejected]:::risk
  T1[Typosquat or hijacked package]:::risk -.->|"attack"| DEP
  T2[Compromised maintainer or tag]:::risk -.->|"attack"| BASE
  T3[Tampered build or stolen CI token]:::risk -.->|"attack"| BUILD
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*Attacks enter at dependencies, base images and the build itself; signatures and provenance checked at deploy make anything that did not come from your own build stop at the gate.*

### Controls, cheapest first

1. **Lock and pin.** Commit lock files (`package-lock.json`, `poetry.lock`, `uv.lock`, `go.sum`) and install from them in CI (`npm ci`, `pip install --require-hashes`). Pin base images and CI actions by digest or commit SHA, not mutable tags.
2. **Registry hygiene.** Pull through an internal proxy or mirror (Artifactory, Nexus, a cloud artifact registry), so builds do not depend on the public internet and you can block packages. Reserve your internal package names on public registries to prevent dependency confusion. Watch new dependencies in review: who maintains it, how many, how old.
3. **Software composition analysis (SCA).** Scan dependencies and images for known vulnerabilities (Dependabot, Renovate, OSV-Scanner, Trivy, Grype, Snyk). Update continuously in small batches; a weekly automated update PR is cheaper than a yearly upgrade project.
4. **Minimal images.** Distroless, Chainguard-style or slim images ship fewer packages, so fewer findings and fewer attack paths ([9.1](../../09-delivery/01-containers-and-docker/README.md)).
5. **SBOMs.** A software bill of materials lists every component and version in an artifact, in SPDX or CycloneDX format. Generate one per release (Syft, Trivy, build-tool plugins) and store it with the artifact. When the next Log4Shell lands, "where do we run it?" becomes a query, not a week of grepping.
6. **Signing.** Sign images and artifacts, for example with Sigstore cosign keyless signing, where the signature is tied to the CI job's OIDC identity and logged in the public Rekor transparency log. Verify at deploy with an admission policy (Kyverno, Sigstore policy-controller, or your platform's equivalent).
7. **Provenance (SLSA).** SLSA (Supply-chain Levels for Software Artifacts) Build levels describe how trustworthy a build is: L1 provenance exists, L2 it is signed by a hosted build platform, L3 the build platform is hardened so one build cannot tamper with another. Provenance says which source commit, which builder and which steps produced the artifact; checking it at deploy catches artifacts built outside your pipeline.

### Prioritising findings

Scanners report hundreds of CVEs. Rank by real risk: is the vulnerable code reachable from your service, is it exploited in the wild (CISA's Known Exploited Vulnerabilities catalog, EPSS probability), and is the service exposed? Use VEX (Vulnerability Exploitability eXchange) statements to record "not affected" decisions so they stop reappearing ([6.10](../10-vulnerability-management/README.md)).

## In practice

A CI job that scans, produces an SBOM, signs and attests:

```yaml
# GitHub Actions, after the image is built and pushed as $IMAGE@$DIGEST
permissions: { contents: read, packages: write, id-token: write }
steps:
  - uses: aquasecurity/trivy-action@<pinned-sha>
    with: { image-ref: "${{ env.IMAGE }}@${{ env.DIGEST }}", severity: "CRITICAL,HIGH", exit-code: "1", ignore-unfixed: true }
  - run: syft "$IMAGE@$DIGEST" -o cyclonedx-json > sbom.cdx.json
  - uses: sigstore/cosign-installer@<pinned-sha>
  - run: |
      cosign sign --yes "$IMAGE@$DIGEST"
      cosign attest --yes --type cyclonedx --predicate sbom.cdx.json "$IMAGE@$DIGEST"
```

And verification, which an admission policy performs on every deploy:

```bash
cosign verify "$IMAGE@$DIGEST" \
  --certificate-identity-regexp '^https://github.com/example/orders/.github/workflows/release.yml@refs/heads/main$' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

## Production checklist

- [ ] Lock files are committed and CI installs from them; images and CI actions are pinned by digest or SHA.
- [ ] Dependencies come through an internal proxy; internal package names are reserved publicly.
- [ ] Automated update PRs run at least weekly; criticals have a fix deadline.
- [ ] Every release has an SBOM stored with the artifact.
- [ ] Images are signed in CI and verified at deploy; unsigned images are rejected.
- [ ] Builds produce provenance; the target SLSA Build level is stated and checked.

## Common mistakes

- **Mutable tags.** `FROM node:latest` or `uses: some/action@v1` can change under you overnight.
- **Scanning without acting.** A dashboard with 4,000 findings that nobody owns protects nothing; prioritise and set deadlines.
- **Signing without verifying.** A signature nobody checks at deploy is decoration.
- **Big-bang upgrades.** Two years of skipped updates become a quarter-long migration; update continuously.
- **Trusting install scripts.** `postinstall` hooks run arbitrary code on developer laptops and CI; disable or review them.

## Summary

- Lock, pin by digest, and pull through a registry you control.
- Scan dependencies and images continuously and fix by real risk.
- Produce an SBOM per release; sign artifacts and verify at deploy.
- SLSA provenance proves which source and builder produced an artifact.
- Supply-chain controls live in CI and admission policy, so they apply to every release automatically.

For dependency confusion, install scripts and cooldowns, hermetic and reproducible builds, provenance checked at deploy and VEX, read the Deep chapter [14.11 AppSec and supply-chain security in depth](../../14-specialisations/11-appsec-and-supply-chain-depth/README.md) when you own the pipeline.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- OpenSSF, [Concise Guide for Developing More Secure Software](https://best.openssf.org/Concise-Guide-for-Developing-More-Secure-Software) and [Concise Guide for Evaluating Open Source Software](https://best.openssf.org/Concise-Guide-for-Evaluating-Open-Source-Software).
- Russ Cox, [Timeline of the xz open source attack](https://research.swtch.com/xz-timeline) (2024). A detailed case study.
- Alex Birsan, [Dependency Confusion](https://medium.com/@alex.birsan/dependency-confusion-4a5d60fec610) (2021), the write-up that named the attack.

### Watch

- [CNCF YouTube channel](https://www.youtube.com/@cncf): talks from SupplyChainSecurityCon and KubeCon on Sigstore, SLSA and SBOMs.

### Reference

- [SLSA specification](https://slsa.dev/), [Sigstore documentation](https://docs.sigstore.dev/), [in-toto](https://in-toto.io/).
- [CycloneDX](https://cyclonedx.org/) and [SPDX](https://spdx.dev/) SBOM standards.
- [OSV](https://osv.dev/), CISA [Known Exploited Vulnerabilities](https://www.cisa.gov/known-exploited-vulnerabilities-catalog), [OpenSSF Scorecard](https://scorecard.dev/).
