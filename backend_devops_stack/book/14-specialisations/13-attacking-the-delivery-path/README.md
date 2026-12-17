# 14.13 Attacking the delivery path: CI/CD red teaming

> Track: **Deep** · Time: ~40 min · Prerequisites: [9.6 Pipeline security](../../09-delivery/06-pipeline-security/README.md), [14.11 AppSec and supply-chain security in depth](../11-appsec-and-supply-chain-depth/README.md)
>
> You will be able to: threat-model a delivery pipeline the way an attacker sees it, recognise the main CI/CD attack classes from the OWASP Top 10 CI/CD Security Risks, learn from real pipeline compromises, review workflows for injection, privileged triggers, cache and token risks, isolate runners, run an authorised assessment of your own pipelines with clear rules of engagement, and run purple-team exercises that turn findings into tested detections and hardening.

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

### What real compromises teach

Each well-documented incident maps to a control you can check in your own pipelines:

| Incident | What happened (simplified) | Control it argues for |
| --- | --- | --- |
| SolarWinds (2020) | Attackers inside the vendor's build environment inserted code into the product during compilation, so signed releases carried a backdoor. | Hardened, isolated builds; reproducible builds and provenance that independent parties can check ([14.11](../11-appsec-and-supply-chain-depth/README.md)). |
| Codecov (2021) | A modified upload script, fetched by customers' CI jobs on every run, sent their environment variables (with secrets) to the attacker. | Never pipe remote scripts into a shell in CI; pin and verify by hash; keep secrets out of steps that do not need them. |
| PyTorch research (2024) | Security researchers showed that a contributor's pull request could run on persistent self-hosted runners and reach release credentials; it was reported and fixed through the bug bounty. | Ephemeral runners, no self-hosted runners for untrusted pull requests, approval for first-time contributors' workflows. |
| Ultralytics (December 2024) | A `pull_request_target` workflow interpolated attacker-controlled branch names into a shell; the attacker poisoned the build cache, and later release builds published packages with a cryptominer to PyPI. | No untrusted input in `run:` lines, no privileged triggers on untrusted code, release builds that do not trust caches written by other workflows, trusted publishing with attestations. |
| tj-actions/changed-files (March 2025) | The tags of a popular action were moved to a malicious commit that printed runner memory, including secrets, into public workflow logs. | Pin actions by full commit SHA, limit secrets per job, monitor runner egress and log contents. |

The pattern repeats: code the organisation did not review (a fork, a script, a third-party action) runs in a context that holds secrets or release rights. The review questions below look for exactly that.

### Reviewing workflows like an attacker

**Script injection.** Expressions such as `${{ github.event.pull_request.title }}`, issue bodies, branch names, commit messages and artifact names are attacker-controlled. GitHub substitutes them into a `run:` script before the shell sees it, so a crafted title becomes shell code. Pass them through environment variables, which the shell treats as data:

```yaml
# Vulnerable: the title is pasted into the script text
- run: echo "Checking ${{ github.event.pull_request.title }}"

# Safe: the title arrives as an environment variable and is quoted by the shell
- run: echo "Checking $PR_TITLE"
  env:
    PR_TITLE: ${{ github.event.pull_request.title }}
```

**Privileged triggers.** `pull_request_target`, `workflow_run` and `issue_comment` run in the context of the base repository, with its secrets and a write-capable token, even when a fork caused them. They are safe only if they never check out, build or execute the fork's code and never interpolate its text into scripts. A label or comment that "approves" a run is only as strong as who can apply it.

**Tokens.** Set `permissions:` at the top of every workflow (read-only by default) and grant writes per job. Keep `persist-credentials: false` on checkout, so later steps and uploaded artifacts do not carry the token. Cloud roles assumed through OIDC should trust only specific repositories, workflows, branches or environments, never the whole organisation ([14.10](../10-cloud-security-and-zero-trust/README.md)).

**Caches and artifacts.** A cache is shared state between workflow runs. If an untrusted workflow can write a cache entry that a release workflow later restores (for example because both run in the default branch's context), the release builds with attacker-chosen files. Give release builds their own cache keys or no cache, and verify downloaded artifacts by digest before use.

**Environments and approvals.** Put deploy credentials in protected environments that require reviewers and allow only specific branches; then a compromised test job cannot deploy even if it runs.

### Runners: where "runner escape" happens

A runner is a machine that executes whatever the workflow says. Hosted runners are fresh virtual machines for each job and are discarded afterwards. Self-hosted runners are yours, and three things go wrong with them:

- **Persistence**: a non-ephemeral runner keeps files, processes and credentials between jobs, so one malicious job can tamper with every later job, including releases. Use ephemeral runners (one job, then destroyed), for example with Actions Runner Controller on Kubernetes or autoscaling VM pools.
- **Shared hosts**: jobs in containers on one host, especially with the Docker socket mounted or privileged Docker-in-Docker, can reach the host and other jobs. Prefer one VM per job, or rootless and sandboxed builders (gVisor, Kata, or Kaniko and BuildKit in rootless mode) when containers must share nodes ([11.5](../../11-kubernetes/05-kubernetes-security/README.md)).
- **Reach**: a runner inside the corporate network or with a powerful cloud role is a foothold. Give runners their own network segment with egress allow-lists, no access to production, and runner groups that bind sensitive runners to specific repositories and workflows.

### Purple-team exercises

A red-team finding that does not become a detection will be found again by someone else. Purple-teaming runs attack and defence together, one technique at a time:

```mermaid
flowchart LR
  hyp["Hypothesis:<br/>we detect a new self-hosted<br/>runner within 15 minutes"]:::note
  plan["Plan the emulation:<br/>scope, canary secrets,<br/>stop condition, observers"]:::client
  emulate["Red: perform the technique<br/>in a test org or repository"]:::risk
  observe["Blue: watch alerts, logs,<br/>time to detect"]:::service
  gap["Gap found:<br/>no alert, wrong owner,<br/>log not collected"]:::risk
  fix["Fix: new detection rule,<br/>hardening, runbook"]:::infra
  regress["Regression test:<br/>replay the technique in CI<br/>or on a schedule"]:::infra
  matrix[("Coverage matrix:<br/>technique x prevent / detect / respond")]:::data
  hyp -->|"agreed with both teams"| plan
  plan -->|"authorised"| emulate
  emulate -->|"telemetry"| observe
  observe -->|"detected in time"| matrix
  observe -.->|"missed or late"| gap
  gap -->|"ticket with owner"| fix
  fix -->|"verify"| regress
  regress -->|"update"| matrix
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
  classDef note fill:#F1F5F9,stroke:#64748B,color:#334155
```

*Each exercise tests one hypothesis about detection; misses become fixes with regression tests, and the coverage matrix shows what is still blind.*

Map each technique to MITRE ATT&CK so coverage is comparable with the rest of the security programme: supply chain compromise (T1195), unsecured credentials (T1552), valid accounts (T1078), and modification of the build or deployment process. Atomic Red Team provides small, scripted tests for many ATT&CK techniques on hosts; for CI/CD, keep your own library of benign emulations (a workflow that reads a canary secret, a runner registration in a test organisation, a branch-protection override in a sandbox repository), each paired with the alert it must trigger.

Write detections in a portable format such as **Sigma**, which converts to the query language of most SIEMs. Two rules for GitHub audit logs:

```yaml
title: Self-hosted runner registered
id: 4a5f0d6e-3b7c-4e1f-9a52-1c2d3e4f5a6b
status: experimental
description: A new self-hosted runner was added to a repository or organisation; expected only through the platform team's automation.
logsource:
  product: github
  service: audit
detection:
  selection:
    action:
      - repo.register_self_hosted_runner
      - org.register_self_hosted_runner
  filter_automation:
    actor: platform-runner-bot
  condition: selection and not filter_automation
level: high
tags:
  - attack.persistence
---
title: Branch protection overridden
id: 9c1e7b2a-5d4f-4a3e-8b6c-2f1e0d9c8b7a
status: experimental
description: An administrator bypassed branch protection, so a change reached a protected branch without the required checks or reviews.
logsource:
  product: github
  service: audit
detection:
  selection:
    action: protected_branch.policy_override
  condition: selection
level: high
tags:
  - attack.defense_evasion
```

Measure the programme with the time from emulation to alert, the share of techniques with prevention, detection and a runbook, and the number of findings that recur.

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
- [ ] No workflow interpolates event text (titles, branch names, bodies) into `run:` scripts; values pass through environment variables.
- [ ] Every workflow sets read-only `permissions:` by default; checkouts do not persist credentials.
- [ ] Release builds do not restore caches that untrusted workflows can write, and verify artifacts by digest.
- [ ] Deploy credentials live in protected environments with required reviewers and branch rules.
- [ ] Runners are ephemeral, segmented, and bound to specific repositories through runner groups.
- [ ] Purple-team exercises run on a schedule, and a coverage matrix tracks prevention, detection and response per technique.

## Common mistakes

- **`pull_request_target` plus checkout of the PR head.** The most common path to secret theft.
- **Persistent self-hosted runners for public repositories.** One malicious PR can own the machine for every later job.
- **Testing without authorisation.** It is illegal and harms trust; get written scope first.
- **Real secrets in proof of concept.** Use canaries; never move real credentials.
- **Event text pasted into shell scripts.** A pull-request title is attacker input; pass it through an environment variable.
- **Shared caches between untrusted and release workflows.** Cache poisoning turns a test job into a release compromise.
- **The Docker socket mounted into CI jobs.** It is root on the host for every job on that runner.
- **Red-team reports without detections.** The same path will be used again; every finding needs an alert and a regression test.

## Summary

- The CI runner is the pivot to production; model every way untrusted code or dependencies reach it.
- The OWASP Top 10 CI/CD Security Risks name the attack classes, with poisoned pipeline execution foremost.
- Assess only with written authorisation, prove impact safely, and turn findings into fixes and detections.
- Real incidents (SolarWinds, Codecov, the PyTorch research, Ultralytics, tj-actions) share one pattern: unreviewed code running where secrets or release rights are.
- Review workflows for script injection, privileged triggers, token scope, cache trust and environment protection.
- Make runners ephemeral, isolated and segmented; never let untrusted pull requests reach self-hosted runners.
- Purple-team one technique at a time, write detections in Sigma, map them to ATT&CK, and track coverage.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- OWASP, [Top 10 CI/CD Security Risks](https://owasp.org/www-project-top-10-ci-cd-security-risks/) and the [CI/CD Security Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/CI_CD_Security_Cheat_Sheet.html).
- PyPI blog, [Supply-chain attack analysis: Ultralytics](https://blog.pypi.org/posts/2024-12-11-ultralytics-attack-analysis/) (December 2024).
- GitHub Security Lab, [Keeping your GitHub Actions and workflows secure: preventing pwn requests](https://securitylab.github.com/research/github-actions-preventing-pwn-requests) and [untrusted input](https://securitylab.github.com/research/github-actions-untrusted-input).
- GitHub, [Security hardening for GitHub Actions](https://docs.github.com/en/actions/security-for-github-actions/security-guides/security-hardening-for-github-actions).

### Watch

- [CI/CD Top 10 Security Risks](https://www.rsaconference.com/Library/presentation/USA/2022/CICD%20Top%2010%20Security%20Risks) (RSA Conference 2022).

### Reference

- [zizmor](https://docs.zizmor.sh/), [Gato-X](https://github.com/AdnaneKhan/gato-x), [MITRE ATT&CK](https://attack.mitre.org/).
- [Sigma rules](https://sigmahq.io/docs/basics/rules.html), [Atomic Red Team](https://github.com/redcanaryco/atomic-red-team), [Actions Runner Controller](https://docs.github.com/en/actions/hosting-your-own-runners/managing-self-hosted-runners-with-actions-runner-controller/about-actions-runner-controller), [GitHub audit log events](https://docs.github.com/en/organizations/keeping-your-organization-secure/managing-security-settings-for-your-organization/audit-log-events-for-your-organization).
