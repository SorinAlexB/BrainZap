# 9.6 Pipeline security and hardening

> Track: **Core** · Time: ~20 min · Prerequisites: [9.3 Continuous integration with GitHub Actions and GitLab CI](../03-continuous-integration-with-github-actions/README.md), [6.7 Software supply chain security](../../06-security/07-software-supply-chain/README.md)
>
> You will be able to: threat-model a CI/CD system, prevent poisoned pipeline execution, give each job only the permissions and secrets it needs, isolate runners, pin and scan workflow dependencies, and protect the path to production with environments and approvals.

## Why this matters

A CI/CD system can push code to production and usually holds the keys to the registry, the cloud and sometimes the database. Attackers know that compromising one pipeline is often easier than attacking production directly: in March 2025 a popular GitHub Action (`tj-actions/changed-files`) was altered to dump CI secrets into public build logs of thousands of repositories. Chapter 6.6 covers the security checks a pipeline runs; this chapter is about securing the pipeline itself.

## The essentials

### The attack surface

```mermaid
flowchart LR
  Att[Attacker]:::risk
  PR["Pull request from a fork<br/>or a compromised account"]:::client --> Trig{"Workflow trigger"}:::service
  Trig -->|"untrusted code runs<br/>with secrets: PPE"| Run["Runner executes jobs"]:::infra
  Dep["Third-party actions,<br/>plugins, base images"]:::data -->|"tag moved to malicious commit"| Run
  Run -->|"long-lived cloud keys"| Cloud[(Cloud account)]:::data
  Run -->|"push"| Reg[(Registry)]:::data
  Run -->|"deploy"| Prod[Production]:::service
  Run -.->|"self-hosted, persistent:<br/>malware survives"| Next[Next job on same runner]:::risk
  Att -->|"opens"| PR
  Att -->|"compromises maintainer of"| Dep
  classDef client fill:#E0F2FE,stroke:#0369A1,color:#0C4A6E
  classDef service fill:#DCFCE7,stroke:#15803D,color:#14532D
  classDef data fill:#FEF3C7,stroke:#B45309,color:#78350F
  classDef infra fill:#EDE9FE,stroke:#6D28D9,color:#4C1D95
  classDef risk fill:#FEE2E2,stroke:#B91C1C,color:#7F1D1D
```

*The two main ways in are untrusted code running with secrets and compromised dependencies; everything the runner can reach is then exposed.*

OWASP's Top 10 CI/CD Security Risks names the main classes: insufficient flow control, identity and access problems, dependency chain abuse, **poisoned pipeline execution (PPE)**, insufficient pipeline-based access controls, poor credential hygiene, insecure configuration, ungoverned third-party services, improper artifact integrity validation, and insufficient logging.

### Poisoned pipeline execution

PPE happens when an attacker can change what a privileged pipeline runs: editing the workflow file in a pull request, changing a script or Makefile the workflow calls, or injecting text that the workflow evaluates. Defences:

- Pull requests from forks run without secrets and with read-only tokens. In GitHub Actions, `pull_request` does this; `pull_request_target` and `workflow_run` run with the base repository's privileges, so never check out and execute the PR's code in them.
- Never interpolate untrusted input (PR titles, branch names, issue bodies) directly into shell: pass it through an environment variable and quote it.
- Require review for changes to workflow files, CI scripts and build configuration (CODEOWNERS on `.github/workflows/`, `Jenkinsfile`, `.gitlab-ci.yml`).

### Least privilege for every job

- Default the job token to read-only (`permissions: contents: read`) and grant writes per job.
- Use **OIDC federation** to the cloud with trust conditions on repository, branch and environment, instead of stored keys ([6.5](../../06-security/05-secrets-and-identity/README.md)).
- Put deploy credentials in **protected environments** that only the main branch can use, with required reviewers and wait timers for production.
- Separate build from deploy: the build job never has production credentials.

### Pin and watch dependencies of the pipeline

Third-party actions, orbs, Jenkins plugins and CI base images are code that runs with your secrets. Pin actions to a full commit SHA (tags can be moved), let Dependabot or Renovate propose updates, restrict which actions are allowed at the organisation level, and prefer well-maintained sources. Scan workflows with linters such as actionlint and zizmor.

### Runners

GitHub-hosted and GitLab SaaS runners are fresh VMs per job. Self-hosted runners must be **ephemeral** (one job per runner, then destroyed, for example with Actions Runner Controller on Kubernetes), never attached to public repositories, on an isolated network with egress restricted to what builds need, and without cloud instance roles broader than the job requires.

### Integrity and logging

Build once, sign the artifact and attach provenance (SLSA, Sigstore), and verify signatures at deploy time so only artifacts from your pipeline can run ([6.7](../../06-security/07-software-supply-chain/README.md)). Keep CI audit logs (who changed workflows, who approved deploys, which secrets were accessed) in central logging with alerts.

## In practice

A hardened GitHub Actions workflow:

```yaml
name: ci
on:
  pull_request:                 # forks get no secrets and a read-only token
  push:
    branches: [main]
permissions:
  contents: read                # default for every job
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683   # v4.2.2, pinned by SHA
        with: { persist-credentials: false }
      - name: Greet the PR safely
        env: { TITLE: "${{ github.event.pull_request.title }}" }   # never inline into run:
        run: echo "Testing: $TITLE"
      - run: make test
  deploy:
    if: github.ref == 'refs/heads/main'
    needs: test
    runs-on: ubuntu-latest
    environment: production     # required reviewers, main branch only
    permissions:
      contents: read
      id-token: write           # OIDC to the cloud, no stored keys
    steps:
      - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683
        with: { persist-credentials: false }
      - run: ./ci/deploy.sh
```

Check the pinned SHA against the action's release you intend to use; the one above is an example.

## Production checklist

- [ ] Fork PRs run without secrets; privileged triggers never execute PR code.
- [ ] Untrusted event data is passed through environment variables, never inlined into scripts.
- [ ] Default token permissions are read-only; writes are granted per job.
- [ ] Cloud access uses OIDC with branch and environment conditions; no long-lived keys in CI.
- [ ] Production deploys use a protected environment with required reviewers.
- [ ] Third-party actions and plugins are pinned by SHA, allow-listed and updated by a bot.
- [ ] Self-hosted runners are ephemeral, isolated and never used for public repositories.
- [ ] Workflow changes need CODEOWNERS review; CI audit logs are kept centrally.

## Common mistakes

- **`pull_request_target` with a checkout of the PR head.** The attacker's code runs with your secrets.
- **Inlining `${{ github.event.* }}` in `run:` blocks.** A crafted branch name or title becomes shell injection.
- **One all-powerful CI token.** Every job, including tests of untrusted code, can push to production.
- **Floating tags for actions.** A compromised maintainer moves `v4` to malicious code and you run it.
- **Persistent self-hosted runners.** Malware from one job waits for the next job's secrets.

## Summary

- The pipeline is a production system with production keys; threat-model it.
- Stop poisoned pipeline execution: no secrets for untrusted code, no inlined untrusted input, reviewed workflow changes.
- Least privilege per job, OIDC instead of keys, protected environments for deploys.
- Pin and scan pipeline dependencies; run ephemeral, isolated runners.
- Sign and verify artifacts; log and alert on pipeline changes.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## Go deeper

### Read

- OWASP, [Top 10 CI/CD Security Risks](https://owasp.org/www-project-top-10-ci-cd-security-risks/).
- Palo Alto Networks, [Poisoned Pipeline Execution: a technical deep dive](https://www.paloaltonetworks.com/blog/prisma-cloud/poisoned-pipeline-execution-deep-dive).
- GitHub, [Secure use reference for GitHub Actions](https://docs.github.com/en/actions/reference/security/secure-use).

### Watch

- "From YAML to Root: CI/CD Pipeline Attacks and Countermeasures", [hack.lu 2025 talk page](https://pretalx.com/hack-lu-2025/talk/CGRNFY/).

### Reference

- MITRE ATT&CK, [T1677 Poisoned Pipeline Execution](https://attack.mitre.org/techniques/T1677).
- [actionlint](https://github.com/rhysd/actionlint), [zizmor](https://github.com/zizmorcore/zizmor), [Actions Runner Controller](https://github.com/actions/actions-runner-controller).
- [SLSA](https://slsa.dev/) and [Sigstore](https://www.sigstore.dev/).
