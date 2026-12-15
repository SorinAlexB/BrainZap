# 14.13 Attacking the delivery path: CI/CD red teaming

> Track: **Deep** · Time: ~20 min · Prerequisites: [9.6 Pipeline security](../../09-delivery/06-pipeline-security/README.md), [14.11 AppSec and supply-chain security in depth](../11-appsec-and-supply-chain-depth/README.md)
>
> You will be able to: threat-model a delivery pipeline the way an attacker sees it, recognise the main CI/CD attack classes from the OWASP Top 10 CI/CD Security Risks, run an authorised assessment of your own pipelines with clear rules of engagement, and turn findings into detections and hardening.

## Why this matters

A CI/CD system holds the keys to everything: source code, cloud credentials, signing identities and the power to deploy to production. Attackers know this; pipeline compromises have hit major open-source projects and vendors, and the March 2025 compromise of the widely used `tj-actions/changed-files` GitHub Action leaked secrets from thousands of repositories' workflow logs. Red teamers and security engineers who specialise here test pipelines the way attackers would, with permission, so defenders fix the gaps first. This chapter is for assessing systems you own or are authorised to test.

## The essentials

### The attacker's view of a pipeline

```mermaid
flowchart TB
  Ext[External contributor<br/>or compromised account]:::risk -->|"opens PR or pushes branch"| Repo[Source repository]:::service
  Repo -->|"workflow triggered"| Runner[CI runner]:::infra
  Runner -->|"reads"| Sec[(Secrets, OIDC tokens,<br/>caches, artifacts)]:::data
  Runner -->|"deploys with"| Cloud[Cloud and production]:::infra
  Dep[Third-party actions<br/>and packages]:::note -->|"code runs inside"| Runner
  Ext -.->|"1 poisoned pipeline execution:<br/>untrusted code runs with secrets"| Runner
  Dep -.->|"2 compromised dependency<br/>or mutable action tag"| Runner
  Runner -.->|"3 persistence on<br/>self-hosted runner"| Runner
  Sec -.->|"4 secret exfiltration via logs,<br/>artifacts or network"| Ext
  Runner -.->|"5 cache or artifact poisoning<br/>reaches release builds"| Cloud
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*The runner is the pivot point: anything that runs code there with secrets or deploy rights in reach is a path to production.*

### Attack classes (OWASP Top 10 CI/CD Security Risks)

- **Insufficient flow control**: code can reach production without review (direct pushes, bypassable branch protection).
- **Inadequate identity and access management**: stale accounts, broad tokens, over-privileged `GITHUB_TOKEN`.
- **Dependency chain abuse**: dependency confusion, typosquatting, compromised or retagged actions.
- **Poisoned pipeline execution (PPE)**: changing what the pipeline runs, directly (editing the workflow), indirectly (editing a script or Makefile the workflow calls), or through privileged triggers such as `pull_request_target` that run with secrets on untrusted code.
- **Insufficient pipeline-based access controls**: one runner or token with access to everything.
- **Improper artifact integrity validation**: unsigned artifacts, no provenance checks.
- **Insecure system configuration**, **ungoverned third-party services**, **insufficient credential hygiene** and **insufficient logging and visibility** complete the list.

### Running an authorised assessment

1. **Rules of engagement** in writing: scope (organisations, repositories, runners, cloud accounts), allowed techniques, data handling, timing, emergency contacts, and a stop condition. No testing of third-party projects without their permission.
2. **Enumerate**: workflows with privileged triggers, self-hosted runners attached to public repositories, secrets per workflow, token permissions, mutable action references. Defensive linters such as zizmor and enumeration frameworks such as Gato-X (from security researcher Adnan Khan) automate much of this.
3. **Prove impact safely**: use canary secrets and benign payloads; never exfiltrate real credentials or touch production data.
4. **Report and fix**: each finding gets a fix, a detection and a regression check in CI.

### Detection

Audit logs of the source platform (workflow changes, new self-hosted runners, permission changes, secret access), cloud audit logs for unusual use of CI roles, network egress monitoring from runners (tools such as StepSecurity Harden-Runner), and alerts when a workflow's OIDC token is used from an unexpected place.

## In practice

The classic privileged-trigger mistake, and the fix:

```yaml
# Vulnerable: runs fork code with secrets and a write token
on: pull_request_target
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          ref: ${{ github.event.pull_request.head.sha }}   # untrusted code
      - run: npm ci && npm test                            # executes it
        env:
          NPM_TOKEN: ${{ secrets.NPM_TOKEN }}
```

```yaml
# Fixed: untrusted code runs without secrets and with a read-only token
on: pull_request
permissions:
  contents: read
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683   # pinned SHA
        with: { persist-credentials: false }
      - run: npm ci --ignore-scripts && npm test
```

Work that truly needs secrets for pull requests (for example commenting results) moves to a separate `workflow_run` job that never executes PR code.

## Production checklist

- [ ] Every assessment has written rules of engagement and authorisation.
- [ ] No workflow runs untrusted code with secrets, write tokens or deploy roles.
- [ ] Self-hosted runners are ephemeral and never attached to public repositories.
- [ ] Third-party actions are pinned by SHA and reviewed; workflows are linted in CI.
- [ ] Platform and cloud audit logs feed detections for pipeline tampering and unusual CI credential use.
- [ ] Findings become fixes, detections and regression checks.

## Common mistakes

- **`pull_request_target` plus checkout of the PR head.** The most common path to secret theft.
- **Persistent self-hosted runners for public repositories.** One malicious PR can own the machine for every later job.
- **Testing without authorisation.** It is illegal and harms trust; get written scope first.
- **Real secrets in proof of concept.** Use canaries; never move real credentials.

## Summary

- The CI runner is the pivot to production; model every way untrusted code or dependencies reach it.
- The OWASP Top 10 CI/CD Security Risks name the attack classes, with poisoned pipeline execution foremost.
- Assess only with written authorisation, prove impact safely, and turn findings into fixes and detections.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- OWASP, [Top 10 CI/CD Security Risks](https://owasp.org/www-project-top-10-ci-cd-security-risks/) and the [CI/CD Security Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/CI_CD_Security_Cheat_Sheet.html).
- GitHub, [Security hardening for GitHub Actions](https://docs.github.com/en/actions/security-for-github-actions/security-guides/security-hardening-for-github-actions).

### Watch

- [CI/CD Top 10 Security Risks](https://www.rsaconference.com/Library/presentation/USA/2022/CICD%20Top%2010%20Security%20Risks) (RSA Conference 2022).

### Reference

- [zizmor](https://docs.zizmor.sh/), [Gato-X](https://github.com/AdnaneKhan/gato-x), [MITRE ATT&CK](https://attack.mitre.org/).
