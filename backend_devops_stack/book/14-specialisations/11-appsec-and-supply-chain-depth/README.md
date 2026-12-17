# 14.11 AppSec and supply-chain security in depth

> Track: **Deep** · Time: ~40 min · Prerequisites: [6.6 Code security in the pipeline](../../06-security/06-code-security-in-the-pipeline/README.md), [6.7 Software supply chain](../../06-security/07-software-supply-chain/README.md)
>
> You will be able to: run an application security programme measured with OWASP SAMM, verify applications against ASVS, scale security through champions and paved roads, write custom SAST rules, review code for the vulnerability classes scanners miss, triage bug bounty reports with CVSS 4.0, defend against dependency attacks, and harden the software supply chain with SLSA provenance verified at deploy, hermetic and reproducible builds, keyless signing, SBOMs and VEX.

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

- **SLSA** (Supply-chain Levels for Software Artifacts) Build track levels require provenance (L1), a hosted build platform that signs it (L2), and hardened, isolated builds (L3). Version 1.2 (November 2025) adds a Source track for how changes are reviewed and protected before they reach the build.
- **Sigstore**: keyless signing with short-lived certificates tied to a workload identity (cosign, Fulcio, Rekor transparency log); GitHub artifact attestations build on it.
- **SBOM and VEX**: SBOMs (CycloneDX or SPDX) list components; VEX statements say whether a known vulnerability actually affects your product, cutting noise for customers.
- **Dependency intake**: a proxy registry, a policy for adding dependencies (maintenance, popularity, scorecard results from OpenSSF Scorecard), and pinning third-party CI actions by commit SHA ([9.6](../../09-delivery/06-pipeline-security/README.md)).

### Custom rules for your own dangerous patterns

Generic scanners know generic bugs. The vulnerabilities that hurt a specific codebase are often its own patterns: a helper that builds SQL from strings, an internal HTTP client that follows redirects to any host, an authorisation decorator that teams forget. A custom rule turns one fixed bug into a whole class prevented. Semgrep rules match code structure, not text, so they survive formatting and renaming:

```yaml
rules:
  - id: orders-raw-sql-format
    languages: [python]
    severity: ERROR
    message: >
      SQL built with string formatting reaches db.execute. Pass parameters separately:
      db.execute("... WHERE id = %s", (order_id,)). See ADR-0031.
    patterns:
      - pattern-either:
          - pattern: $DB.execute(f"...", ...)
          - pattern: $DB.execute("..." % $X, ...)
          - pattern: $DB.execute("...".format(...), ...)
    metadata:
      cwe: "CWE-89: SQL Injection"
      owasp: "A03:2021 Injection"
```

Write rules from real findings (every bug-bounty report and pentest finding should ask "could a rule have caught this?"), test them against code samples that must and must not match (Semgrep supports `# ruleid:` and `# ok:` annotations in test files), start them in warn mode, and promote to blocking once the false-positive rate is near zero. Reviewed exceptions use an inline `# nosemgrep: orders-raw-sql-format` comment with the reason next to it, so they show up in code review and can be counted. For data-flow questions (does user input reach this sink through any path?) taint-mode rules or CodeQL queries do what pattern rules cannot.

### Secure code review: what scanners miss

Scanners find injection sinks and known-vulnerable libraries. They are poor at logic: whether the right check happens in the right place. A reviewer with a short list of questions catches most of it:

| Area | Questions to ask in review |
| --- | --- |
| Authentication flows | Are session tokens rotated at login and revoked at logout and password change? Are reset tokens single-use, short-lived and compared in constant time? Is MFA enforced on the server, not only in the UI? |
| Authorisation | Is ownership checked on every object access (`order.tenant_id == user.tenant_id`), not only on list endpoints? Is the check in a central library rather than repeated per handler? Do admin routes deny by default? |
| Injection | Do all queries, shell calls and template renders take parameters separately? Is any input used to build a file path, a URL to fetch (SSRF), a regular expression or an LDAP filter? |
| Deserialisation | Does any code turn untrusted bytes into objects with a format that can execute code (Python pickle, Java native serialisation, YAML loaders with arbitrary tags)? Use data-only formats and schemas. |
| Secrets and crypto | Are secrets read from the secret store, never logged, never in URLs? Are standard library primitives used (no home-made crypto, no ECB, no MD5 for passwords)? |
| Errors and logging | Do errors leak stack traces or internal ids to clients? Are security events (login failures, permission denials) logged with enough context and without personal data? |

Spend review time by risk: changes to authentication, authorisation, payment and data-export code get a champion's review; a threat model from [6.4](../../06-security/04-threat-modelling/README.md) tells you which components those are.

### Bug bounty and report triage

External reports arrive through a security contact (`security.txt`), a vulnerability disclosure policy or a paid bounty platform. Triage is a pipeline: reproduce in a non-production environment, find the root cause and the affected versions, score severity, fix, verify, reward and disclose.

**CVSS 4.0** (November 2023) scores a vulnerability from its base metrics (attack vector, attack complexity, attack requirements, privileges required, user interaction, and impact on confidentiality, integrity and availability of the vulnerable and of subsequent systems), optionally adjusted by threat metrics (is it exploited?) and environmental metrics (how important is the affected asset here?). Use the base score for comparability and your own context for priority: an authenticated IDOR in an internal tool and the same bug in the customer API share a base score but not an urgency. Pair it with the EPSS probability and the CISA Known Exploited Vulnerabilities list for third-party issues ([6.10](../../06-security/10-vulnerability-management/README.md)).

Good programmes answer within a published time, keep reporters informed, pay consistently against a public table, and never threaten good-faith researchers. Every valid report also asks the programme question: which control, rule or paved-road change would have prevented the whole class?

### Dependency attacks and how to defend against them

```mermaid
flowchart LR
  subgraph attacks["How malicious code gets in"]
    typo["Typosquat:<br/>reqeusts, @acme-utils"]:::risk
    conf["Dependency confusion:<br/>public package with your<br/>internal name, higher version"]:::risk
    takeover["Maintainer account<br/>takeover or social engineering<br/>(the xz backdoor)"]:::risk
    action["Compromised CI action<br/>or tag moved to malicious commit"]:::risk
  end
  subgraph defences["Defences at intake"]
    proxy["Proxy registry with<br/>allow-list and scoped names"]:::infra
    lock["Lockfile with hashes,<br/>install scripts off by default"]:::service
    cool["Cooldown: wait days<br/>before adopting new releases"]:::service
    pin["Actions pinned by commit SHA,<br/>least-privilege tokens"]:::service
    score["Intake review:<br/>Scorecard, maintainers, age"]:::note
  end
  build["Your build"]:::infra
  typo -->|"blocked: not on allow-list"| proxy
  conf -->|"blocked: internal scope<br/>resolves only privately"| proxy
  takeover -->|"often caught by the community<br/>within days"| cool
  action -->|"tag move has no effect"| pin
  proxy -->|"approved packages"| lock
  score -->|"new dependency approved"| proxy
  lock -->|"exact, verified versions"| build
  cool -->|"aged release"| lock
  pin -->|"immutable action code"| build
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Each attack has a matching control at intake; together they mean a new malicious version must be approved, aged and pinned before it can reach a build.*

- **Dependency confusion** works because some package managers pick the highest version across public and private registries. Use scoped or namespaced internal packages (`@acme/…`), configure the scope to resolve only from the private registry, and reserve your names on public registries.
- **Install-time scripts** (`postinstall`, `setup.py`) run code before anyone reviews it. Disable them by default (`npm config set ignore-scripts true`, pnpm only runs approved build scripts by default since version 10) and allow-list the few packages that need them.
- **Cooldowns** delay adopting a new release by a few days (Renovate's `minimumReleaseAge`, Dependabot's `cooldown`, pnpm's `minimumReleaseAge`, as of 2026); most malicious releases are found and pulled within that window. Exempt security patches you have assessed.
- **Lockfiles with integrity hashes** make every install reproducible and detect a registry serving different bytes for the same version; CI installs with `npm ci`, `pip install --require-hashes` or the equivalent.
- **Open-source risk** is about people as much as code: OpenSSF Scorecard checks branch protection, code review, pinned dependencies, signed releases and maintenance activity; a package with one maintainer and no review is a business-continuity risk too. For critical abandoned packages, plan to fork, fund or replace.

### Hermetic and reproducible builds

A **hermetic** build declares every input (source revision, toolchain, dependencies by hash) and has no network access during the build, so nothing undeclared can slip in. A **reproducible** build produces bit-for-bit identical output from the same inputs, so anyone can rebuild and compare. Together they turn "trust the build server" into "verify the build server": a second, independent builder producing the same digest is strong evidence that neither was tampered with, which is how the Reproducible Builds project and distributions such as Debian check their packages. Typical sources of non-determinism are timestamps (set `SOURCE_DATE_EPOCH`), file ordering in archives, embedded paths and build ids, and unpinned base images; Bazel, Nix and Go's default toolchain make reproducibility much easier than ad-hoc scripts.

### Verify provenance at deploy

Provenance is useless unless something checks it. A SLSA provenance document is an in-toto attestation: a signed statement whose subject is the artifact digest and whose predicate records the builder identity, the build type, the source repository and revision, and the parameters. The deploy-time policy should verify the signature and then the claims: built by our trusted builder, from our repository, from a protected branch or tag.

```yaml
apiVersion: kyverno.io/v1
kind: ClusterPolicy
metadata:
  name: require-slsa-provenance
spec:
  validationFailureAction: Enforce
  webhookTimeoutSeconds: 15
  rules:
    - name: verify-signature-and-provenance
      match:
        any:
          - resources:
              kinds: [Pod]
              namespaces: [prod]
      verifyImages:
        - imageReferences: ["ghcr.io/acme/*"]
          mutateDigest: true                    # pin the running image to the verified digest
          attestors:
            - entries:
                - keyless:
                    issuer: https://token.actions.githubusercontent.com
                    subject: "https://github.com/acme/*/.github/workflows/release.yml@refs/heads/main"
                    rekor:
                      url: https://rekor.sigstore.dev
          attestations:
            - type: https://slsa.dev/provenance/v1
              attestors:
                - entries:
                    - keyless:
                        issuer: https://token.actions.githubusercontent.com
                        subject: "https://github.com/acme/*/.github/workflows/release.yml@refs/heads/main"
              conditions:
                - all:
                    - key: "{{ buildDefinition.externalParameters.workflow.repository }}"
                      operator: Equals
                      value: "https://github.com/acme/orders-api"
                    - key: "{{ buildDefinition.externalParameters.workflow.ref }}"
                      operator: Equals
                      value: "refs/heads/main"
```

The policy rejects an image signed by anyone else, an image built from a fork or a feature branch, and an image with no provenance. (Kyverno 1.14 and later also offer an `ImageValidatingPolicy` type that expresses the same checks in CEL; Sigstore's policy-controller and Ratify are alternatives.) Roll it out in `Audit` mode first and watch the policy reports; then switch to `Enforce` per namespace, with a documented break-glass procedure that is itself logged.

**SBOMs and VEX in practice.** Generate the SBOM in the build (Syft, Trivy or the build tool's plugin), attach it as a signed attestation, and store it where vulnerability monitoring can query it, so that when a new CVE appears you can answer "where do we run this?" in minutes. Publish VEX statements (OpenVEX or CycloneDX VEX) for vulnerabilities you have analysed: `not_affected` with a justification such as `vulnerable_code_not_in_execute_path`, `affected` with the fix plan, or `fixed`. Scanners that read VEX suppress the analysed noise for you and your customers.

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
- [ ] Custom SAST rules exist for the codebase's own dangerous patterns, with tests, and grow from real findings.
- [ ] Authentication, authorisation and payment changes get a champion's review against a written checklist.
- [ ] External reports have a published channel, response times and CVSS 4.0-based triage.
- [ ] Internal packages are scoped to the private registry; install scripts are off by default; updates have a cooldown.
- [ ] Deploy-time policy verifies signer identity and provenance claims (repository, ref, builder), not only a signature.
- [ ] SBOMs are queryable when a new CVE appears, and VEX statements are published for analysed vulnerabilities.

## Common mistakes

- **Counting findings as success.** Thousands of unfixed alerts mean the programme is failing.
- **Verifying that a signature exists, not who signed.** Any attacker can sign with their own identity.
- **Security as a gate at the end.** Late findings are expensive and resented; shift left with champions.
- **SBOMs nobody reads.** Connect them to vulnerability monitoring and VEX.
- **Internal package names that also resolve publicly.** Dependency confusion needs nothing else; scope them.
- **Pinning actions by tag.** Tags can be moved to a malicious commit, as in the tj-actions incident; pin by full SHA.
- **Provenance generated but never checked.** Without a deploy-time policy on repository and ref, a fork's build passes.
- **Custom rules shipped as blocking on day one.** A noisy rule teaches developers to ignore the scanner; start in warn mode.
- **Severity from the base score alone.** The same CVSS score means different urgency on an internal tool and a public API.

## Summary

- Run AppSec as a measured programme (SAMM, ASVS) scaled through champions and paved roads.
- Tune tools for trust and prioritise by reachability and risk.
- Secure the supply chain end to end with SLSA provenance, keyless signing, SBOMs, VEX and dependency intake.
- Turn every real finding into a custom rule or a paved-road change; review logic (authn, authz, deserialisation, SSRF) by hand where scanners are blind.
- Triage reports with CVSS 4.0 plus context, EPSS and KEV, and respond to researchers predictably.
- Defend intake against typosquats, dependency confusion and maintainer compromise with scoped proxies, lockfiles, disabled install scripts and cooldowns.
- Hermetic, reproducible builds make the builder verifiable; a deploy-time policy that checks provenance claims makes the whole chain enforceable.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- Tanya Janca, *Alice and Bob Learn Application Security* (Wiley, 2020).
- [OWASP SAMM](https://owaspsamm.org/) and [OWASP ASVS](https://owasp.org/www-project-application-security-verification-standard/).
- [SLSA specification](https://slsa.dev/spec/) (v1.2 adds the [Source track](https://slsa.dev/spec/v1.2/source-requirements)) and [Sigstore documentation](https://docs.sigstore.dev/).
- [Reproducible Builds](https://reproducible-builds.org/docs/) documentation, including `SOURCE_DATE_EPOCH`.
- Alex Birsan, [Dependency confusion: how I hacked into Apple, Microsoft and dozens of other companies](https://medium.com/@alex.birsan/dependency-confusion-4a5d60fec610) (2021).

### Watch

- Dan Lorenc, [The past, present, and future of supply chain security](https://learning.acm.org/techtalks/chainsecurity) (ACM TechTalk).

### Reference

- [OpenSSF Scorecard](https://scorecard.dev/), [CycloneDX](https://cyclonedx.org/), [OpenVEX](https://github.com/openvex/spec), [Kyverno](https://kyverno.io/docs/).
- [Semgrep rule syntax](https://semgrep.dev/docs/writing-rules/rule-syntax) and [testing rules](https://semgrep.dev/docs/writing-rules/testing-rules), [CodeQL](https://codeql.github.com/docs/).
- [CVSS v4.0 specification](https://www.first.org/cvss/v4-0/specification-document) (FIRST), [EPSS](https://www.first.org/epss/), [CISA KEV catalogue](https://www.cisa.gov/known-exploited-vulnerabilities-catalog).
- [Kyverno verifyImages and attestations](https://kyverno.io/docs/policy-types/cluster-policy/verify-images/), [in-toto attestation framework](https://github.com/in-toto/attestation), [Renovate minimum release age](https://docs.renovatebot.com/key-concepts/minimum-release-age/).
